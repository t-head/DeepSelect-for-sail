#pragma once

#include "indexer_stream_exact.cuh"

namespace indexer {

__host__ __device__ inline bool use_balanced_collect(const TopkSelectArgs& a) {
    return a.batch_size >= 64u && a.batch_size <= 512u;
}

__host__ __device__ inline bool use_bimodal_short_rows(const TopkSelectArgs& a) {
    return use_balanced_collect(a) && a.vocab_size <= 262144u;
}

namespace detail {

template <bool IN_PLACE>
__device__ __forceinline__ unsigned* coop_fail_flags(TopkSelectArgs a) {
    constexpr uint64_t stride = IN_PLACE ? uint64_t(SGLANG_WORKSPACE_WORDS)
                                         : uint64_t(SGLANG_WORKSPACE_WORDS + SGLANG_SPLIT_EXTRA_WORDS);
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(a.batch_size) * stride;
}

template <uint32_t THREADS, bool RETRY = false, unsigned MAX_SAMPLES = 16384u, bool DECODE = true>
__device__ __forceinline__ void sample_pivot_body(TopkSelectArgs a, StreamingHistogram<THREADS>& sh,
                                                 unsigned row = blockIdx.x, unsigned pre_len = UINT32_MAX) {
    constexpr unsigned ITEMS = MAX_SAMPLES / THREADS;
    static_assert(ITEMS >= 4u && (ITEMS % 4u) == 0u);
    __shared__ unsigned sm_nan;
    const unsigned t = threadIdx.x, lane = t & 31u;
    auto* meta = sample_meta(a, row);
    if (t == 0) {
        meta[0] = meta[1] = meta[2] = meta[3] = meta[4] = meta[5] = meta[6] = meta[7] = 0u;
        if (a.ppu_split_count > 1u) coop_fail_flags<false>(a)[row] = 0u;
        else coop_fail_flags<true>(a)[row] = 0u;
        sm_nan = 0u;
    }
    unsigned len = pre_len;
    if (len == UINT32_MAX) len = topk_select_fp32::resolve_row_length<DECODE>(a, row);
    if (len <= a.topk) return;
    unsigned samples = min(len, len >= 262144u ? 8192u : len >= 131072u ? 4096u : len >= 65536u ? 1024u : 512u);
    if (a.ppu_split_count > 1u && len >= 65536u) {
        const unsigned power = 32u - __clz(len - 1u);
        samples = max(samples, min(16384u, 1u << (power - 5u)));
    } else if (a.topk == 2048u && len < 65536u) {
        samples = min(len, max(samples, 2048u));
    } else if (a.topk == 2048u && len >= 65536u && len < 131072u) {
        const unsigned power = 32u - __clz((len - 1u) / 48u);
        samples = max(samples, 1u << power);
    }
    if constexpr (RETRY) {
        if (a.topk == 2048u && a.ppu_split_count == 1u && samples <= 2048u && len >= 16384u)
            samples = max(samples, 2048u);
    }
    if constexpr (MAX_SAMPLES < 16384u) samples = min(samples, MAX_SAMPLES);
    const bool pow2_samples = (samples & (samples - 1u)) == 0u;
    const unsigned sample_shift = pow2_samples ? (31u - __clz(samples)) : 0u;
    for (unsigned b = t; b < 4096u; b += THREADS) sh.hist[b] = 0u;
    __syncthreads();

    const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    const bool jitter_vec = aligned && pow2_samples && samples >= 4u && len >= samples && samples < len;
    const bool coal16 = jitter_vec && (samples >= 16384u || (DeviceArchTraits::kArchCode == 150 && samples >= 4096u));
    const bool coal8 = jitter_vec && !coal16 && a.ppu_split_count > 1u && a.batch_size >= 16u && samples >= 4096u && len <= 163840u;
    const unsigned coal_width = coal16 ? 16u : 8u;
    const unsigned groups = samples >> 2;
    const unsigned group_shift = sample_shift >= 2u ? (sample_shift - 2u) : 0u;
    const unsigned stride4 = jitter_vec ? max(1u, len >> sample_shift) : 1u;
    const unsigned max_pos4 = len >= 4u ? ((len - 4u) & ~3u) : 0u;
    const unsigned seg_shift = coal16 ? (sample_shift - 4u) : (coal8 ? (sample_shift - 3u) : 0u);
    const unsigned seg_span = (coal16 || coal8) ? max(coal_width, len >> seg_shift) : 16u;
    const unsigned max_seg_start = len >= coal_width ? ((len - coal_width) & ~3u) : 0u;

    unsigned keys[ITEMS];
    unsigned invalid = 0u;
    const auto add_bin12 = [&](unsigned key, bool valid) {
        const unsigned bin = valid ? (key >> 20) : 4096u;
        const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
        if (__all_sync(0xffffffffu, valid && bin == b0)) {
            if (lane == 0) atomicAdd(&sh.hist[b0], 32u);
        } else if (valid) {
            atomicAdd(&sh.hist[bin], 1u);
        }
    };
    const auto jitter_col4 = [&](unsigned g) -> unsigned {
        if (coal16 || coal8) {
            const unsigned seg = coal16 ? (g >> 2) : (g >> 1);
            const unsigned sub = coal16 ? (g & 3u) : (g & 1u);
            const unsigned base = unsigned((uint64_t(seg) * len) >> seg_shift);
            const unsigned seed = RETRY ? (seg + 17u) : seg;
            const unsigned h = ((seed * 2654435761u) >> 16) & 0xffffu;
            const unsigned slack = seg_span > coal_width ? (seg_span - coal_width) : 0u;
            const unsigned start = (base + unsigned((uint64_t(h) * slack) >> 16)) & ~3u;
            return min(start, max_seg_start) + (sub << 2);
        }
        const unsigned base = unsigned(((uint64_t(g) * len) >> group_shift) & ~3ull);
        const unsigned seed = RETRY ? (g + 17u) : g;
        const unsigned h = ((seed * 2654435761u) >> 16) & 0xffffu;
        const unsigned off4 = unsigned((uint64_t(h) * stride4) >> 16) << 2;
        return min(base + off4, max_pos4);
    };

    if (jitter_vec) {
        constexpr unsigned VECS = ITEMS / 4u;
    #pragma unroll
        for (unsigned v = 0; v < VECS; ++v) {
            const unsigned g = t + v * THREADS;
            const bool active = g < groups;
            uint4 words{0u, 0u, 0u, 0u};
            if (active) words = *reinterpret_cast<const uint4*>(x + jitter_col4(g));
            const unsigned raw4[4] = {words.x, words.y, words.z, words.w};
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool is_nan = active && is_nan_bits(raw4[j]);
                if (is_nan) invalid = 1u;
                const unsigned key = active && !is_nan ? canonical_key_from_bits(raw4[j]) : 0u;
                keys[v * 4u + j] = key;
                add_bin12(key, active && !is_nan);
            }
        }
    } else {
    #pragma unroll
        for (unsigned i = 0; i < ITEMS; ++i) {
            const unsigned j = t + i * THREADS;
            const bool active = j < samples;
            const unsigned bits = active ? x[j] : 0u;
            const bool is_nan = active && is_nan_bits(bits);
            if (is_nan) invalid = 1u;
            const unsigned key = active && !is_nan ? canonical_key_from_bits(bits) : 0u;
            keys[i] = key;
            add_bin12(key, active && !is_nan);
        }
    }
    if (__any_sync(0xffffffffu, invalid) && lane == 0) atomicOr(&sm_nan, 1u);
    __syncthreads();
    if (sm_nan) {
        if (t == 0) meta[2] = 1u;
        if (a.ppu_split_count > 1u) {
            auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
            topk_select_fp32::write_nan_sentinel_cta<int, DECODE>(a, out);
            if (t == 0) meta[3] = 0x53485254u;
        }
        return;
    }

    const uint64_t denominator = uint64_t(len) * 8u;
    const unsigned zero_heavy = sh.hist[0x800u] * 4u >= samples;
    unsigned scale;
    if constexpr (RETRY) {
        scale = 16u;
    } else if (a.ppu_split_count > 1u) {
        scale = (len > 32u * samples && zero_heavy) ? 18u : 14u;
    } else {
        scale = 14u;
    }
    const unsigned tail = unsigned((uint64_t(a.topk) * samples * scale + denominator - 1u) / denominator);
    const unsigned guard = a.ppu_split_count > 1u ? 6u : (len < 65536u ? 4u : 8u);
    const unsigned rank0 = min(samples, tail + guard);
    select_hist<THREADS, 4096>(sh, rank0);

    unsigned rank = rank0 - sh.above;
    unsigned total_above = sh.above;
    unsigned equal = sh.equal;
    unsigned prefix = sh.threshold << 20;
    unsigned mask = 0xfff00000u;
    const unsigned stop_equal = max(1u, unsigned((uint64_t(1024u) * samples) / len));
    __syncthreads();

    if (prefix == 0xff800000u) {
        if (t == 0) meta[0] = 0xff800000u;
        return;
    }

    const int shifts[3] = {12, 4, 0};
    const unsigned shift_masks[3] = {255u, 255u, 15u};
    const unsigned target_cap = a.ppu_split_count > 1u ? 3840u : 5120u;
    for (unsigned pass = 0;
         pass < 3u && equal > stop_equal && equal > 1u &&
         uint64_t(total_above + equal) * len > uint64_t(target_cap) * samples;
         ++pass) {
        const int shift = shifts[pass];
        const unsigned smask = shift_masks[pass];
        const unsigned nbins = smask + 1u;
        if (t < nbins) sh.hist[t] = 0u;
        __syncthreads();
    #pragma unroll
        for (unsigned i = 0; i < ITEMS; ++i) {
            const bool active = jitter_vec ? (t + (i >> 2) * THREADS < groups) : (t + i * THREADS < samples);
            const bool valid = active && (keys[i] & mask) == prefix;
            const unsigned bin = valid ? ((keys[i] >> shift) & smask) : nbins;
            const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
            if (__all_sync(0xffffffffu, valid && bin == b0)) {
                if (lane == 0) atomicAdd(&sh.hist[b0], 32u);
            } else if (valid) {
                atomicAdd(&sh.hist[bin], 1u);
            }
        }
        __syncthreads();
        if (pass < 2u) select_hist<THREADS, 256>(sh, rank);
        else select_hist<THREADS, 16>(sh, rank);
        total_above += sh.above;
        rank -= sh.above;
        equal = sh.equal;
        prefix |= sh.threshold << shift;
        mask |= smask << shift;
        __syncthreads();
    }

    unsigned lower = max(0x007fffffu, prefix);
    if (lower == 0x80000000u && total_above > 0u) lower = 0x80000001u;
    if (t == 0) meta[0] = lower;
}

template <uint32_t THREADS, unsigned MAX_SAMPLES = 16384u, bool DET_MODE = true, bool DECODE = true>
__device__ __forceinline__ void sample_pivot(TopkSelectArgs a) {
    union PivotSmem {
        StreamingHistogram<THREADS> sh;
        topk_select_fp32::RowShared<THREADS / 32, true> row_smem;
    };
    __shared__ PivotSmem u;
    const unsigned row = blockIdx.x, t = threadIdx.x;
    if (row == 0u && t == 0u) {
        coop_fail_flags<false>(a)[a.batch_size] = 0u;
    }
    const unsigned end = topk_select_fp32::resolve_row_length<DECODE>(a, row);
    if (end <= a.topk) {
        auto* meta = sample_meta(a, row);
        if (t == 0) {
            meta[0] = meta[1] = meta[2] = meta[3] = meta[4] = meta[5] = meta[6] = meta[7] = 0u;
            coop_fail_flags<false>(a)[row] = 0u;
        }
        const unsigned len = end;
        auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        bool row_nan = false;
        if (!DECODE || !topk_decode_skip_short_nan(a)) {
            const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
            const bool aligned_row = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
            bool lane_nan = false;
            const unsigned vec_end = aligned_row ? (len & ~3u) : 0u;
            for (unsigned col = t * 4u; col < vec_end; col += THREADS * 4u) {
                const uint4 v = *reinterpret_cast<const uint4*>(scores + col);
                lane_nan |= is_nan_bits(v.x) | is_nan_bits(v.y) | is_nan_bits(v.z) | is_nan_bits(v.w);
            }
            for (unsigned col = vec_end + t; col < len; col += THREADS)
                lane_nan |= is_nan_bits(scores[col]);
            row_nan = __syncthreads_or(lane_nan);
        }
        if (row_nan) {
            topk_select_fp32::write_nan_sentinel_cta<int, DECODE>(a, out);
            if (t == 0) {
                meta[2] = 1u;
                meta[3] = 0x53485254u;
            }
        } else {
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            write_short_indices<int, THREADS>(out, a.topk, len, offset, a.idx_oob_fill_value);
            if (t == 0) meta[3] = 0x53485254u;
        }
        return;
    }
    if constexpr (THREADS == 512u) {
        if (use_bimodal_short_rows(a) && end <= SGLANG_SAMPLE_CAPACITY) {
            auto* meta = sample_meta(a, row);
            if (t == 0u) {
                meta[0] = meta[1] = meta[2] = meta[3] = meta[4] = meta[5] = meta[6] = meta[7] = 0u;
                coop_fail_flags<false>(a)[row] = 0u;
            }
            const unsigned len = end;
            const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
            auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            uint32_t keys[32]{};
        #pragma unroll
            for (unsigned v = 0u; v < 4u; ++v) {
                const unsigned col = (v * 512u + t) * 4u;
                const uint4 w = load4(scores, col, len);
                keys[v * 4u + 0u] = w.x;
                keys[v * 4u + 1u] = w.y;
                keys[v * 4u + 2u] = w.z;
                keys[v * 4u + 3u] = w.w;
            }
            topk_select_fp32::transpose_radix_keys<true, true>(keys);
            uint32_t mantissa = 0u, exponent = 0u, saturated_exponent = 0xffffffffu;
        #pragma unroll
            for (uint32_t bit = 0u; bit < 23u; ++bit) mantissa |= keys[bit];
        #pragma unroll
            for (uint32_t bit = 23u; bit < 31u; ++bit) {
                exponent |= keys[bit];
                saturated_exponent &= keys[bit];
            }
            if (__syncthreads_or((saturated_exponent & mantissa) != 0u)) {
                topk_select_fp32::write_nan_sentinel_cta<int, DECODE>(a, out);
                if (t == 0u) {
                    meta[2] = 1u;
                    meta[3] = 0x53485254u;
                }
                return;
            }
            const uint32_t negative = keys[31] & (exponent | mantissa);
        #pragma unroll
            for (uint32_t bit = 0u; bit < 31u; ++bit) keys[bit] ^= negative;
            keys[31] = ~negative;

            constexpr uint32_t stride = 4u * 512u;
            const uint32_t rem_elems = len > t * 4u ? len - t * 4u : 0u;
            const uint32_t active = min(16u, rem_elems / stride * 4u + min(rem_elems % stride, 4u));
            uint32_t candidates = active ? (0xffffffffu >> (32u - active)) : 0u;
            uint32_t accepted = 0u, remaining = a.topk, total_candidates = len;
            const uint32_t warp = t >> 5, lane = t & 31u;
            topk_select_fp32::select_digit<30, 16, true, true, true, false>(
                keys, u.row_smem, 31, warp, lane, candidates, accepted, remaining, total_candidates, scores, 0u);
            __syncthreads();
            const uint32_t gt = topk_select_fp32::rank_mask_count(accepted);
            const uint32_t eq = topk_select_fp32::rank_mask_count(candidates);
            if constexpr (DET_MODE) {
                constexpr uint32_t WARPS_BM = 16u;
                const uint32_t packed_tot = (gt << 16) | eq;
                const uint32_t warp_tot = __reduce_add_sync(0xffffffffu, packed_tot);
                if (lane == 0u) u.row_smem.counts[0][warp] = warp_tot;
                __syncthreads();
                const uint32_t lane_tot = lane < WARPS_BM ? u.row_smem.counts[0][lane] : 0u;
                const uint32_t total = __reduce_add_sync(0xffffffffu, lane_tot);
                const uint32_t needed = a.topk - (total >> 16);
                const uint32_t total_eq = total & 65535u;
                __syncthreads();

                uint32_t ties = candidates;
                if (needed == 0u) {
                    ties = 0u;
                } else if (total_eq > needed) {
                    uint32_t rem_ties = needed, det_ties = 0u;
                    for (uint32_t s = 0u; s < 4u; s += 2u) {
                        const uint32_t m0 = (candidates >> (s * 4u)) & 15u;
                        const uint32_t m1 = (candidates >> ((s + 1u) * 4u)) & 15u;
                        const uint32_t p_eq = (__popc(m1) << 16) | __popc(m0);
                        const uint32_t w_eq = __reduce_add_sync(0xffffffffu, p_eq);
                        if (lane == 0u) u.row_smem.counts[0][warp] = w_eq;
                        const uint32_t l_pre = warp_level_exclusive_prefix_sum(p_eq);
                        __syncthreads();
                        const uint32_t wl = lane < WARPS_BM ? u.row_smem.counts[0][lane] : 0u;
                        const uint32_t pre = l_pre + __reduce_add_sync(0xffffffffu, lane < warp ? wl : 0u);
                        const uint32_t pair_tot = __reduce_add_sync(0xffffffffu, wl);
                        __syncthreads();

                        const uint32_t c0 = pair_tot & 65535u, c1 = pair_tot >> 16;
                        if (rem_ties >= c0) {
                            det_ties |= m0 << (s * 4u);
                            rem_ties -= c0;
                        } else {
                            const uint32_t b0 = pre & 65535u;
                            const uint32_t q0 = rem_ties > b0 ? min(rem_ties - b0, uint32_t(__popc(m0))) : 0u;
                            uint32_t t0 = m0, keep0 = 0u;
                            for (uint32_t k = 0u; k < q0; ++k) { keep0 |= t0 & (0u - t0); t0 &= t0 - 1u; }
                            det_ties |= keep0 << (s * 4u);
                            rem_ties = 0u;
                            break;
                        }
                        if (rem_ties > 0u) {
                            if (rem_ties >= c1) {
                                det_ties |= m1 << ((s + 1u) * 4u);
                                rem_ties -= c1;
                            } else {
                                const uint32_t b1 = pre >> 16;
                                const uint32_t q1 = rem_ties > b1 ? min(rem_ties - b1, uint32_t(__popc(m1))) : 0u;
                                uint32_t t1 = m1, keep1 = 0u;
                                for (uint32_t k = 0u; k < q1; ++k) { keep1 |= t1 & (0u - t1); t1 &= t1 - 1u; }
                                det_ties |= keep1 << ((s + 1u) * 4u);
                                rem_ties = 0u;
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    ties = det_ties;
                }
                uint32_t selected = accepted | ties;
                const uint32_t m0 = selected & 15u;
                const uint32_t m1 = (selected >> 4u) & 15u;
                const uint32_t m2 = (selected >> 8u) & 15u;
                const uint32_t m3 = (selected >> 12u) & 15u;
                const uint32_t p01 = (uint32_t(__popc(m1)) << 16) | uint32_t(__popc(m0));
                const uint32_t p23 = (uint32_t(__popc(m3)) << 16) | uint32_t(__popc(m2));
                const uint32_t inc01 = warp_level_inclusive_prefix_sum(p01);
                const uint32_t inc23 = warp_level_inclusive_prefix_sum(p23);
                if (lane == 31u) {
                    u.row_smem.counts[0][warp] = inc01;
                    u.row_smem.counts_one[0][warp] = inc23;
                }
                __syncthreads();
                const uint32_t w01 = lane < WARPS_BM ? u.row_smem.counts[0][lane] : 0u;
                const uint32_t w23 = lane < WARPS_BM ? u.row_smem.counts_one[0][lane] : 0u;
                const uint32_t pre01 = (inc01 - p01) + __reduce_add_sync(0xffffffffu, lane < warp ? w01 : 0u);
                const uint32_t tot01 = __reduce_add_sync(0xffffffffu, w01);
                const uint32_t pre23 = (inc23 - p23) + __reduce_add_sync(0xffffffffu, lane < warp ? w23 : 0u);
                const uint32_t tot23 = __reduce_add_sync(0xffffffffu, w23);
                uint32_t out_base = 0u;
                auto emit_bm = [&](uint32_t st, uint32_t cur, uint32_t pre_c, uint32_t tot_c) {
                    uint32_t pos = out_base + pre_c;
                    while (cur) {
                        const uint32_t e = __ffs(cur) - 1u;
                        cur &= cur - 1u;
                        out[pos++] = int((st * 512u + t) * 4u + e) + offset;
                    }
                    out_base += tot_c;
                };
                emit_bm(0u, m0, pre01 & 65535u, tot01 & 65535u);
                emit_bm(1u, m1, pre01 >> 16,    tot01 >> 16);
                emit_bm(2u, m2, pre23 & 65535u, tot23 & 65535u);
                emit_bm(3u, m3, pre23 >> 16,    tot23 >> 16);
                __syncthreads();
                if (t == 0u) meta[3] = 0x53485254u;
                return;
            }
            const uint32_t packed = (gt << 16) | eq;
            const uint32_t warp_total = __reduce_add_sync(0xffffffffu, packed);
            if (lane == 0u) u.row_smem.counts[0][warp] = warp_total;
            uint32_t preceding = warp_level_exclusive_prefix_sum(packed);
            __syncthreads();
            const uint32_t lane_total = lane < 16u ? u.row_smem.counts[0][lane] : 0u;
            preceding += __reduce_add_sync(0xffffffffu, lane < warp ? lane_total : 0u);
            const uint32_t total = __reduce_add_sync(0xffffffffu, lane_total);
            const uint32_t needed = a.topk - (total >> 16);
            const uint32_t eq_before = preceding & 65535u;
            const uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0u;
            uint32_t out_pos = (preceding >> 16) + min(eq_before, needed);
            uint32_t ties = candidates;
            if (eq > quota) {
                uint32_t retained = 0u;
                for (uint32_t j = 0u; j < quota; ++j) {
                    retained |= ties & (0u - ties);
                    ties &= ties - 1u;
                }
                ties = retained;
            }
            uint32_t selected = accepted | ties;
            while (selected) {
                const uint32_t j = topk_select_fp32::rank_mask_first(selected);
                selected &= selected - 1u;
                const uint32_t col = ((j >> 2) * 512u + t) * 4u + (j & 3u);
                out[out_pos++] = int(col) + offset;
            }
            __syncthreads();
            if (t == 0u) meta[3] = 0x53485254u;
            return;
        }
    }
    sample_pivot_body<THREADS, false, MAX_SAMPLES, DECODE>(a, u.sh, row, end);
}

template <bool NON_LOCAL>
struct CollectStageBuf {
    static constexpr unsigned CAP = 1024u;
    uint2 buf[CAP];
    unsigned cnt;
    unsigned gbase;
};

template <>
struct CollectStageBuf<false> {
    static constexpr unsigned CAP = 0u;
};

template <uint32_t THREADS, bool LOCAL, bool PAIRED_LOADS = true, bool STRICT_POS = false, bool POS_ONLY = STRICT_POS>
__device__ __forceinline__ void sample_collect_scan(TopkSelectArgs a, unsigned row, unsigned len, unsigned lower,
                                                    unsigned* meta, unsigned (&counters)[2], CollectStageBuf<!LOCAL>& stage,
                                                    unsigned part_id = blockIdx.y, unsigned nparts = 0u) {
    const unsigned t = threadIdx.x;
    const auto collect_key = [&](unsigned bits) -> unsigned {
        if constexpr (POS_ONLY) return bits | 0x80000000u;
        else return topk_select_fp32::ordered_key_from_bits(bits);
    };
    const unsigned splits = nparts ? nparts : a.ppu_split_count;
    const float low = __uint_as_float(lower & 0x80000000u ? lower ^ 0x80000000u : ~lower);
    const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
    unsigned base = part_id * THREADS * 4u;
    const unsigned step = splits * THREADS * 4u;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    auto* candidates = reinterpret_cast<uint2*>(meta + 8);
    unsigned maximum_magnitude = 0u;
    const auto in_range = [&](unsigned bits) {
        if constexpr (STRICT_POS) return bits != 0u && bits <= 0x7f800000u;
        else return __uint_as_float(bits) >= low;
    };
    const auto candidate_mask = [&](uint4 v) {
        const unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned em = 0u;
    #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            maximum_magnitude = max(maximum_magnitude, vals[j] & 0x7fffffffu);
            em |= unsigned(in_range(vals[j])) << j;
        }
        return em;
    };
    const auto emit_masked = [&](uint4 first_words, unsigned first_mask, unsigned first_col,
                                 uint4 second_words, unsigned second_mask, unsigned second_col,
                                 bool has_second) {
        const unsigned c0 = __popc(first_mask);
        const unsigned c1 = has_second ? __popc(second_mask) : 0u;
        const unsigned count = c0 + c1;
        if (!__any_sync(0xffffffffu, count)) return;
        const unsigned lane = t & 31u;
        unsigned scan = count;
    #pragma unroll
        for (unsigned offset = 1; offset < 32; offset <<= 1) {
            const unsigned previous = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) scan += previous;
        }
        if constexpr (LOCAL) {
            unsigned start = 0u;
            if (lane == 31u) start = atomicAdd(counters + 1, scan);
            unsigned pos = __shfl_sync(0xffffffffu, start, 31) + scan - count;
            const auto append_local = [&](uint4 words, unsigned mask, unsigned column) {
                const unsigned values[4] = {words.x, words.y, words.z, words.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if (mask & (1u << j)) {
                    if (pos < SAMPLE_CAP) candidates[pos] = {collect_key(values[j]), column + j};
                    ++pos;
                }
            };
            append_local(first_words, first_mask, first_col);
            if (has_second) append_local(second_words, second_mask, second_col);
        } else {
            constexpr unsigned CAP = CollectStageBuf<true>::CAP;
            unsigned s_start = CAP, g_start = 0u;
            if (lane == 31u) {
                if (stage.cnt < CAP) {
                    s_start = atomicAdd(&stage.cnt, scan);
                    if (s_start >= CAP) g_start = atomicAdd(meta + 1, scan);
                    else if (s_start + scan > CAP) g_start = atomicAdd(meta + 1, s_start + scan - CAP);
                } else {
                    g_start = atomicAdd(meta + 1, scan);
                }
            }
            s_start = __shfl_sync(0xffffffffu, s_start, 31);
            g_start = __shfl_sync(0xffffffffu, g_start, 31);
            unsigned idx = scan - count;
            const auto append_staged = [&](uint4 words, unsigned mask, unsigned column) {
                const unsigned values[4] = {words.x, words.y, words.z, words.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if (mask & (1u << j)) {
                    const uint2 pair = {collect_key(values[j]), column + j};
                    if (s_start + idx < CAP) {
                        stage.buf[s_start + idx] = pair;
                    } else {
                        const unsigned g_dst = g_start + (s_start < CAP ? (s_start + idx - CAP) : idx);
                        if (g_dst < SAMPLE_CAP) candidates[g_dst] = pair;
                    }
                    ++idx;
                }
            };
            append_staged(first_words, first_mask, first_col);
            if (has_second) append_staged(second_words, second_mask, second_col);
        }
    };
    if constexpr (PAIRED_LOADS) {
        if (aligned) {
            for (; base + step < full; base += 2u * step) {
                const unsigned first = base + t * 4u, second = first + step;
                uint4 first_words{}, second_words{};
                load_global_pair(x + first, x + second, first_words, second_words);
                const unsigned first_mask = candidate_mask(first_words);
                const unsigned second_mask = candidate_mask(second_words);
                emit_masked(first_words, first_mask, first, second_words, second_mask, second, true);
            }
        }
    }
    for (; base < full; base += step) {
        const unsigned first = base + t * 4u;
        const uint4 v = aligned ? *reinterpret_cast<const uint4*>(x + first)
                                : uint4{x[first], x[first + 1], x[first + 2], x[first + 3]};
        const unsigned em = candidate_mask(v);
        emit_masked(v, em, first, uint4{}, 0u, 0u, false);
    }
    if (base < len) {
        const unsigned first = base + t * 4u;
        const uint4 v = load4(x, first, len);
        const unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned em = 0u;
    #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            maximum_magnitude = max(maximum_magnitude, vals[j] & 0x7fffffffu);
            em |= unsigned(first + j < len && in_range(vals[j])) << j;
        }
        emit_masked(v, em, first, uint4{}, 0u, 0u, false);
    }
    if (__any_sync(0xffffffffu, maximum_magnitude > 0x7f800000u) && (t & 31u) == 0u) atomicOr(meta + 2, 1u);
    if constexpr (LOCAL) {
        __syncthreads();
        if (t == 0) meta[1] = counters[1];
    } else {
        __syncthreads();
        const unsigned buffered = min(stage.cnt, CollectStageBuf<true>::CAP);
        if (buffered) {
            if (t == 0) stage.gbase = atomicAdd(meta + 1, buffered);
            __syncthreads();
            const unsigned base_dst = stage.gbase;
            for (unsigned i = t; i < buffered; i += THREADS) {
                if (base_dst + i < SAMPLE_CAP) candidates[base_dst + i] = stage.buf[i];
            }
        }
    }
}

template <uint32_t THREADS, typename Index, bool VOLATILE_PAIRS = true, bool DET_MODE = true>
__device__ __forceinline__ void finish_certified_candidates(TopkSelectArgs a, Shared<THREADS>& s, unsigned count,
                                                            const uint2* pairs, unsigned row = blockIdx.x,
                                                            unsigned* radix_buf1 = nullptr) {
    constexpr bool DIRECT_R10 = DET_MODE && (THREADS == 512u || THREADS == 1024u);
    bool run_r10_pass12 = false;
    if (count == a.topk && pairs && !a.return_value && !a.sorted_value && !a.sorted_index) {
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        if constexpr (DIRECT_R10) {
            if (radix_buf1 && a.topk <= 2048u && a.vocab_size <= (1u << 24)) {
                const unsigned t = threadIdx.x;
                if constexpr (THREADS == 512u) {
                    static_assert(sizeof(topk_select_fp32::R10_8_6_Scratch<512u>) <= sizeof(SplitWorkUnion<512u>));
                }
                auto& sc = *reinterpret_cast<topk_select_fp32::R10_8_6_Scratch<THREADS>*>(radix_buf1);
                if constexpr (VOLATILE_PAIRS) {
                    const volatile unsigned* vp = reinterpret_cast<const volatile unsigned*>(pairs);
                    for (unsigned i = t; i < a.topk; i += THREADS) sc.buf0[i] = vp[2u * i + 1u];
                } else {
                    for (unsigned i = t; i < a.topk; i += THREADS) sc.buf0[i] = pairs[i].y;
                }
                for (unsigned i = t; i < 1024u; i += THREADS) sc.h0[i] = 0u;
                __syncthreads();
                run_r10_pass12 = topk_select_fp32::sort_indices_r10_8_6_pass0_from_buf0<THREADS, 2048u>(sc, a.topk);
            }
        }
        if (!run_r10_pass12) {
            if constexpr (DET_MODE && !DIRECT_R10) {
                if (a.topk <= 2u * CAP) {
                    if constexpr (VOLATILE_PAIRS) {
                        const volatile unsigned* vp = reinterpret_cast<const volatile unsigned*>(pairs);
                        for (unsigned i = threadIdx.x; i < a.topk; i += THREADS)
                            s.selected[i] = vp[2u * i + 1u];
                    } else {
                        for (unsigned i = threadIdx.x; i < a.topk; i += THREADS)
                            s.selected[i] = pairs[i].y;
                    }
                    __syncthreads();
                    if (radix_buf1 && sort_indices_cub_to_output<THREADS, Index, false>(
                            radix_buf1, s.selected, a.topk, out, offset, a.vocab_size)) {
                        return;
                    }
                    const unsigned* sorted = topk_select_fp32::sort_indices_fast_smem<THREADS, (THREADS != 512u)>(
                        s.selected, radix_buf1, s.hist.data, a.topk, a.vocab_size);
                    topk_select_fp32::store_sorted_indices_vec4<THREADS, Index>(sorted, a.topk, out, offset);
                    return;
                }
            }
            if constexpr (VOLATILE_PAIRS) {
                const volatile unsigned* vp = reinterpret_cast<const volatile unsigned*>(pairs);
                for (unsigned i = threadIdx.x; i < a.topk; i += THREADS)
                    out[i] = Index(vp[2u * i + 1u]) + offset;
            } else {
                for (unsigned i = threadIdx.x; i < a.topk; i += THREADS)
                    out[i] = Index(pairs[i].y) + offset;
            }
            if constexpr (DET_MODE && !DIRECT_R10) {
                sort_selected_output_indices<THREADS, Index>(out, a.topk, offset, s, radix_buf1, a.vocab_size);
            }
            return;
        }
    } else {
        if (count <= 4096u) run_r10_pass12 = sample_select_direct<THREADS, Index, 4096, false, false, VOLATILE_PAIRS, false, DET_MODE, DET_MODE, DIRECT_R10>(a, s, count, pairs, row, radix_buf1);
        else run_r10_pass12 = sample_select_direct<THREADS, Index, 8192, false, false, VOLATILE_PAIRS, false, DET_MODE, DET_MODE, DIRECT_R10>(a, s, count, pairs, row, radix_buf1);
    }
    if constexpr (DIRECT_R10) {
        if (run_r10_pass12) {
            auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
            const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
            auto& sc = *reinterpret_cast<topk_select_fp32::R10_8_6_Scratch<THREADS>*>(radix_buf1);
            topk_select_fp32::sort_indices_r10_8_6_pass12<THREADS, 2048u, Index>(
                sc, a.topk, out, offset, a.vocab_size);
            return;
        }
    }
}

template <uint32_t THREADS, bool LOCAL, bool PAIRED_LOADS = true>
__device__ __forceinline__ void sample_collect_body(TopkSelectArgs a, unsigned row = blockIdx.x,
                                                    unsigned pre_len = UINT32_MAX) {
    __shared__ unsigned counters[2];
    __shared__ CollectStageBuf<!LOCAL> stage;
    const unsigned part = blockIdx.y, t = threadIdx.x;
    auto* meta = sample_meta(a, row);
    if constexpr (LOCAL) {
        if (t == 0) { counters[0] = static_cast<const volatile unsigned*>(meta)[0]; counters[1] = 0u; }
        __syncthreads();
    }
    unsigned len = pre_len;
    if (len == UINT32_MAX) len = topk_select_fp32::resolve_row_length(a, row);
    if (len <= a.topk || part * THREADS * 4u >= len) return;
    if constexpr (!LOCAL) {
        // Only the pivot marker is stable here. Other CTAs may still report NaNs in meta[2].
        if (meta[3] == 0x53485254u) return;
        if (t == 0) stage.cnt = 0u;
        __syncthreads();
    }
    const unsigned lower = LOCAL ? counters[0] : meta[0];
    if (lower == 0x80000001u) sample_collect_scan<THREADS, LOCAL, PAIRED_LOADS, true, true>(a, row, len, lower, meta, counters, stage);
    else if (lower > 0x80000000u) sample_collect_scan<THREADS, LOCAL, PAIRED_LOADS, false, true>(a, row, len, lower, meta, counters, stage);
    else sample_collect_scan<THREADS, LOCAL, PAIRED_LOADS, false, false>(a, row, len, lower, meta, counters, stage);
}

template <uint32_t THREADS, bool PAIRED_LOADS = true>
__device__ __forceinline__ void sample_collect_balanced_body(TopkSelectArgs a) {
    constexpr unsigned MAX_ROWS = 512u;
    constexpr unsigned WARPS = THREADS / 32u;
    static_assert(THREADS >= MAX_ROWS && WARPS <= 32u);
    __shared__ unsigned sm_pref[MAX_ROWS];
    __shared__ unsigned sm_len[MAX_ROWS];
    __shared__ unsigned sm_wsum[WARPS];
    __shared__ unsigned sm_tile_span;
    __shared__ unsigned sm_total_tiles;
    __shared__ unsigned counters[2];
    __shared__ CollectStageBuf<true> stage;

    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const unsigned min_active = use_bimodal_short_rows(a) ? SGLANG_SAMPLE_CAPACITY : a.topk;
    unsigned my_len = 0u;
    if (t < a.batch_size) {
        const unsigned rlen = topk_select_fp32::resolve_row_length(a, t);
        if (rlen > min_active)
            my_len = rlen;
        sm_len[t] = my_len;
    }
    // Pack 4K-block count (bits 0..21) and active-row flag (bit 22) into one 32-bit reduction.
    const unsigned my_4k = my_len ? ((my_len + 4095u) >> 12) : 0u;
    unsigned packed_sum = my_4k | (unsigned(my_len != 0u) << 22);
#pragma unroll
    for (unsigned off = 16u; off > 0u; off >>= 1)
        packed_sum += __shfl_down_sync(0xffffffffu, packed_sum, off);
    if (lane == 0u) sm_wsum[warp] = packed_sum;
    __syncthreads();

    if (warp == 0u) {
        unsigned v = lane < WARPS ? sm_wsum[lane] : 0u;
#pragma unroll
        for (unsigned off = WARPS >> 1; off > 0u; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0u) {
            const unsigned total_4k = v & 0x3fffffu;
            const unsigned active_rows = v >> 22;
            if (total_4k == 0u) {
                sm_total_tiles = 0u;
                sm_tile_span = 12u;
            } else {
                const unsigned slack = min(active_rows, gridDim.x >> 1);
                const unsigned target = max(1u, gridDim.x - slack);
                unsigned shift = 0u;
                while ((total_4k >> shift) > target) ++shift;
                sm_tile_span = 12u + shift;
            }
        }
    }
    __syncthreads();

    const unsigned span_shift = sm_tile_span;
    const unsigned tile_span = 1u << span_shift;
    const unsigned my_rt = my_len ? ((my_len + tile_span - 1u) >> span_shift) : 0u;
    unsigned val = my_rt;
#pragma unroll
    for (unsigned off = 1u; off < 32u; off <<= 1) {
        const unsigned prev = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31u) sm_wsum[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        unsigned wv = lane < WARPS ? sm_wsum[lane] : 0u;
#pragma unroll
        for (unsigned off = 1u; off < WARPS; off <<= 1) {
            const unsigned prev = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < WARPS) sm_wsum[lane] = wv;
    }
    __syncthreads();
    const unsigned warp_base = warp ? sm_wsum[warp - 1u] : 0u;
    const unsigned incl = warp_base + val;
    if (t < a.batch_size) sm_pref[t] = incl;
    if (t == a.batch_size - 1u) sm_total_tiles = incl;
    __syncthreads();

    const unsigned total_tiles = sm_total_tiles;
    if (total_tiles == 0u) return;

    for (unsigned tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        unsigned lo = 0u, hi = a.batch_size - 1u;
        while (lo < hi) {
            const unsigned mid = (lo + hi) >> 1;
            if (sm_pref[mid] > tile_id) hi = mid;
            else lo = mid + 1u;
        }
        const unsigned row = lo;
        const unsigned prev = row ? sm_pref[row - 1u] : 0u;
        const unsigned row_tiles = sm_pref[row] - prev;
        const unsigned local_tile = tile_id - prev;
        const unsigned len = sm_len[row];
        unsigned* meta = sample_meta(a, row);
        if (meta[3] == 0x53485254u) continue;
        const unsigned lower = meta[0];
        if (t == 0u) stage.cnt = 0u;
        __syncthreads();
        if (lower == 0x80000001u)
            sample_collect_scan<THREADS, false, PAIRED_LOADS, true, true>(a, row, len, lower, meta, counters, stage,
                                                                    local_tile, row_tiles);
        else if (lower > 0x80000000u)
            sample_collect_scan<THREADS, false, PAIRED_LOADS, false, true>(a, row, len, lower, meta, counters, stage,
                                                                     local_tile, row_tiles);
        else
            sample_collect_scan<THREADS, false, PAIRED_LOADS, false, false>(a, row, len, lower, meta, counters, stage,
                                                                     local_tile, row_tiles);
        __syncthreads();
    }
}

// Exact O(1)-time kth-smallest (0-based k = remaining - 1) among M <= 128 distinct uint32 column
// indices already gathered into tcols[0..M-1] (caller must __syncthreads() after gather).
// Uses 4-warp register bitonic sort + 5-step branchless binary search; writes threshold into *out_thr.
__device__ __forceinline__ uint32_t select_kth_distinct_128(
    uint32_t* tcols, uint32_t* out_thr, uint32_t M, uint32_t k_idx) {
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    if (M <= 32u) {
        if (warp == 0u) {
            uint32_t v = lane < M ? tcols[lane] : 0xffffffffu;
            #pragma unroll
            for (uint32_t k = 2u; k <= 32u; k <<= 1) {
                const bool asc = ((lane & k) == 0u);
                #pragma unroll
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    const uint32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                    const bool take_min = asc ^ ((lane & j) != 0u);
                    v = take_min ? min(v, other) : max(v, other);
                }
            }
            if (lane == k_idx) *out_thr = v;
        }
        __syncthreads();
        return *out_thr;
    }
    if (warp < 4u) {
        uint32_t v = t < M ? tcols[t] : 0xffffffffu;
        #pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1) {
            const bool asc = ((lane & k) == 0u);
            #pragma unroll
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool take_min = asc ^ ((lane & j) != 0u);
                v = take_min ? min(v, other) : max(v, other);
            }
        }
        tcols[t] = v;
    }
    __syncthreads();
    if (warp < 4u) {
        const uint32_t v = tcols[t];
        if (v != 0xffffffffu) {
            auto count_lt32 = [&](const uint32_t* arr) -> uint32_t {
                uint32_t lo = 0u;
                lo += (arr[lo + 16u] < v) ? 16u : 0u;
                lo += (arr[lo +  8u] < v) ?  8u : 0u;
                lo += (arr[lo +  4u] < v) ?  4u : 0u;
                lo += (arr[lo +  2u] < v) ?  2u : 0u;
                lo += (arr[lo +  1u] < v) ?  1u : 0u;
                lo += (arr[lo]       < v) ?  1u : 0u;
                return lo;
            };
            uint32_t rk = lane;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r != warp) rk += count_lt32(tcols + r * 32u);
            }
            if (rk == k_idx) *out_thr = v;
        }
    }
    __syncthreads();
    return *out_thr;
}

template <uint32_t THREADS, bool DET_MODE>
__device__ __forceinline__ void finish_certified_bitplane(
    TopkSelectArgs a, topk_select_fp32::RowShared<THREADS / 32u, true>& row_smem,
    unsigned count, const uint2* pairs, unsigned row);

template <uint32_t THREADS, bool DET_MODE = true>
__device__ __forceinline__ void finish_certified_bitplane_r9(
    TopkSelectArgs a, topk_select_fp32::RowShared<THREADS / 32u, true>& row_smem,
    unsigned count, const uint2* pairs, unsigned row,
    topk_select_fp32::R9SortScratch<THREADS>& r9) {
    static_assert(THREADS == 512u);
    constexpr unsigned WARPS = THREADS / 32u;
    constexpr unsigned VECS = 4096u / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (a.topk == 0u) return;
    if (count == a.topk && a.topk <= 2048u && a.vocab_size <= (1u << 24)) {
        for (unsigned i = t; i < a.topk; i += THREADS) r9.buf0[i] = pairs[i].y;
    } else {
        if (a.topk > 2048u || a.vocab_size > (1u << 24)) {
            finish_certified_bitplane<THREADS, DET_MODE>(a, row_smem, count, pairs, row);
            return;
        }
        uint32_t keys[32]{};
        uint32_t valid_keys = 0u, lo = 0xffffffffu, hi = 0u;
        const bool aligned_pairs = (reinterpret_cast<uintptr_t>(pairs) & 15u) == 0u;
        constexpr bool det = DET_MODE;
        const auto fold_neg0 = [&](uint32_t k) -> uint32_t {
            if constexpr (DET_MODE) return (det && k == 0x7fffffffu) ? 0x80000000u : k;
            else return k;
        };
        #pragma unroll
        for (unsigned v = 0u; v < VECS; ++v) {
            const unsigned base_p = (v * THREADS + t) * 2u;
            if (base_p + 1u < count) {
                const uint4 w = aligned_pairs
                    ? *reinterpret_cast<const uint4*>(pairs + base_p)
                    : uint4{pairs[base_p].x, pairs[base_p].y, pairs[base_p + 1u].x, pairs[base_p + 1u].y};
                const uint32_t k0 = fold_neg0(w.x);
                const uint32_t k1 = fold_neg0(w.z);
                keys[2u * v] = k0;
                keys[2u * v + 1u] = k1;
                lo = min(lo, min(k0, k1));
                hi = max(hi, max(k0, k1));
                valid_keys |= 3u << (2u * v);
            } else if (base_p < count) {
                const uint32_t k0 = fold_neg0(pairs[base_p].x);
                keys[2u * v] = k0;
                lo = min(lo, k0);
                hi = max(hi, k0);
                valid_keys |= 1u << (2u * v);
            }
        }
        lo = __reduce_min_sync(0xffffffffu, lo);
        hi = __reduce_max_sync(0xffffffffu, hi);
        if (lane == 0u) { row_smem.minima[warp] = lo; row_smem.maxima[warp] = hi; }
        if (t == 0u) r9.wsum[0] = 0u;
        __syncthreads();
        lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? row_smem.minima[lane] : 0xffffffffu);
        hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? row_smem.maxima[lane] : 0u);
        uint32_t candidates = valid_keys, accepted = 0u, remaining = a.topk, total_candidates = count;
        if (hi > lo) {
            topk_select_fp32::transpose_radix_keys<true, true>(keys);
            const int top_bit = 31 - __clz(lo ^ hi);
            topk_select_fp32::select_digit<30, WARPS, true, true, true, false>(
                keys, row_smem, top_bit, warp, lane, candidates, accepted, remaining, total_candidates, nullptr, 0u);
            __syncthreads();
        }
        if (det && remaining > 0u && total_candidates > remaining) {
            if (total_candidates <= 128u) {
                // O(1) 4-warp bitonic+bsearch tie threshold in r9.buf0[0..127] (vs 12-barrier select_digit<22>).
                uint32_t* tcols = r9.buf0;
                uint32_t em = candidates;
                while (em) {
                    const uint32_t j = topk_select_fp32::rank_mask_first(em);
                    em &= em - 1u;
                    const unsigned p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
                    tcols[atomicAdd(&r9.wsum[0], 1u)] = pairs[p].y;
                }
                __syncthreads();
                const uint32_t thr = select_kth_distinct_128(tcols, &r9.wsum[0], total_candidates, remaining - 1u);
                uint32_t kept = 0u;
                em = candidates;
                while (em) {
                    const uint32_t j = topk_select_fp32::rank_mask_first(em);
                    em &= em - 1u;
                    const unsigned p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
                    if (pairs[p].y <= thr) kept |= 1u << j;
                }
                accepted |= kept;
                candidates = 0u;
                remaining = 0u;
            } else {
                // Resolve remaining ties strictly by ascending global column index (~col_idx), reusing keys[]
                // with compile-time indices so HGGC never spills keys[32] (128 B) to local stack.
                #pragma unroll
                for (unsigned j = 0u; j < 2u * VECS; ++j) {
                    if ((candidates >> j) & 1u) {
                        const unsigned p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
                        keys[j] = (~pairs[p].y) & 0xffffffu;
                    } else {
                        keys[j] = 0u;
                    }
                }
                #pragma unroll
                for (unsigned j = 2u * VECS; j < 32u; ++j) keys[j] = 0u;
                topk_select_fp32::transpose_radix_keys<true, true>(keys);
                const int col_top = a.vocab_size > 1u ? min(23, 31 - __clz(a.vocab_size - 1u)) : 0;
                topk_select_fp32::select_digit<22, WARPS, true, true, true, false>(
                    keys, row_smem, col_top, warp, lane, candidates, accepted, remaining, total_candidates, nullptr, 0u);
                __syncthreads();
            }
        }
        const uint32_t gt = topk_select_fp32::rank_mask_count(accepted);
        const uint32_t eq = topk_select_fp32::rank_mask_count(candidates);
        const uint32_t packed = (gt << 16) | eq;
        const uint32_t warp_total = __reduce_add_sync(0xffffffffu, packed);
        if (lane == 0u) row_smem.counts[0][warp] = warp_total;
        uint32_t preceding = warp_level_exclusive_prefix_sum(packed);
        __syncthreads();
        const uint32_t lane_total = lane < WARPS ? row_smem.counts[0][lane] : 0u;
        preceding += __reduce_add_sync(0xffffffffu, lane < warp ? lane_total : 0u);
        const uint32_t total = __reduce_add_sync(0xffffffffu, lane_total);
        const uint32_t needed = a.topk - (total >> 16);
        const uint32_t eq_before = preceding & 65535u;
        const uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0u;
        uint32_t out_pos = (preceding >> 16) + min(eq_before, needed);
        uint32_t ties = candidates;
        if (eq > quota) {
            uint32_t retained = 0u;
            for (uint32_t j = 0u; j < quota; ++j) {
                retained |= ties & (0u - ties);
                ties &= ties - 1u;
            }
            ties = retained;
        }
        uint32_t selected = accepted | ties;
        while (selected) {
            const uint32_t j = topk_select_fp32::rank_mask_first(selected);
            selected &= selected - 1u;
            const uint32_t p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
            r9.buf0[out_pos++] = pairs[p].y;
        }
    }
    __syncthreads();
    topk_select_fp32::sort_indices_r9_p0atom_impl<THREADS, 2048u, int>(
        r9, r9.buf0, a.topk, out, offset, a.vocab_size);
}

template <uint32_t THREADS, bool DET_MODE = true>
__device__ __forceinline__ void finish_certified_bitplane(
    TopkSelectArgs a, topk_select_fp32::RowShared<THREADS / 32u, true>& row_smem,
    unsigned count, const uint2* pairs, unsigned row) {
    static_assert(THREADS == 512u || THREADS == 1024u);
    constexpr unsigned WARPS = THREADS / 32u;
    constexpr unsigned VECS = 4096u / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (a.topk == 0u) return;
    constexpr bool det = DET_MODE;
    if (count == a.topk) {
        for (unsigned i = t; i < a.topk; i += THREADS) out[i] = int(pairs[i].y) + offset;
        return;
    }
    uint32_t keys[32]{};
    uint32_t valid_keys = 0u, lo = 0xffffffffu, hi = 0u;
    const auto fold_neg0 = [&](uint32_t k) -> uint32_t {
        if constexpr (DET_MODE) return (det && k == 0x7fffffffu) ? 0x80000000u : k;
        else return k;
    };
    const bool aligned_pairs = (reinterpret_cast<uintptr_t>(pairs) & 15u) == 0u;
#pragma unroll
    for (unsigned v = 0u; v < VECS; ++v) {
        const unsigned base_p = (v * THREADS + t) * 2u;
        if (base_p + 1u < count) {
            const uint4 w = aligned_pairs
                ? *reinterpret_cast<const uint4*>(pairs + base_p)
                : uint4{pairs[base_p].x, pairs[base_p].y, pairs[base_p + 1u].x, pairs[base_p + 1u].y};
            const uint32_t k0 = fold_neg0(w.x);
            const uint32_t k1 = fold_neg0(w.z);
            keys[2u * v] = k0;
            keys[2u * v + 1u] = k1;
            lo = min(lo, min(k0, k1));
            hi = max(hi, max(k0, k1));
            valid_keys |= 3u << (2u * v);
        } else if (base_p < count) {
            const uint2 p0 = pairs[base_p];
            const uint32_t k0 = fold_neg0(p0.x);
            keys[2u * v] = k0;
            lo = min(lo, k0);
            hi = max(hi, k0);
            valid_keys |= 1u << (2u * v);
        }
    }
    topk_select_fp32::transpose_radix_keys<true, true>(keys);
    const uint32_t warp_lo = __reduce_min_sync(0xffffffffu, lo);
    const uint32_t warp_hi = __reduce_max_sync(0xffffffffu, hi);
    if (lane == 0u) {
        row_smem.minima[warp] = warp_lo;
        row_smem.maxima[warp] = warp_hi;
    }
    __syncthreads();
    lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? row_smem.minima[lane] : 0xffffffffu);
    hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? row_smem.maxima[lane] : 0u);
    __syncthreads();
    const int first_bit = (lo == hi) ? -1 : (31 - __clz(lo ^ hi));
    uint32_t candidates = valid_keys, accepted = 0u, remaining = a.topk, total_candidates = count;
    topk_select_fp32::select_digit<30, WARPS, true, true, true, false>(
        keys, row_smem, first_bit, warp, lane, candidates, accepted, remaining, total_candidates, nullptr, 0u);
    __syncthreads();
    if constexpr (DET_MODE) if (remaining > 0u && total_candidates > remaining) {
        // Resolve excess ties among `candidates` using inverted 24-bit column indices (~col), reusing keys[].
    #pragma unroll
        for (unsigned j = 0u; j < 2u * VECS; ++j) {
            if ((candidates >> j) & 1u) {
                const unsigned p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
                keys[j] = (~pairs[p].y) & 0xffffffu;
            } else {
                keys[j] = 0u;
            }
        }
        #pragma unroll
        for (unsigned j = 2u * VECS; j < 32u; ++j) keys[j] = 0u;
        topk_select_fp32::transpose_radix_keys<true, true>(keys);
        const int col_top = a.vocab_size > 1u ? min(23, 31 - __clz(a.vocab_size - 1u)) : 0;
        topk_select_fp32::select_digit<22, WARPS, true, true, true, false>(
            keys, row_smem, col_top, warp, lane, candidates, accepted, remaining, total_candidates, nullptr, 0u);
        __syncthreads();
    }
    const uint32_t gt = topk_select_fp32::rank_mask_count(accepted);
    const uint32_t eq = topk_select_fp32::rank_mask_count(candidates);
    const uint32_t packed = (gt << 16) | eq;
    const uint32_t warp_total = __reduce_add_sync(0xffffffffu, packed);
    if (lane == 0u) row_smem.counts[0][warp] = warp_total;
    uint32_t preceding = warp_level_exclusive_prefix_sum(packed);
    __syncthreads();
    const uint32_t lane_total = lane < WARPS ? row_smem.counts[0][lane] : 0u;
    preceding += __reduce_add_sync(0xffffffffu, lane < warp ? lane_total : 0u);
    const uint32_t total = __reduce_add_sync(0xffffffffu, lane_total);
    const uint32_t needed = a.topk - (total >> 16);
    const uint32_t eq_before = preceding & 65535u;
    const uint32_t quota = needed > eq_before ? min(needed - eq_before, eq) : 0u;
    uint32_t out_pos = (preceding >> 16) + min(eq_before, needed);
    uint32_t ties = candidates;
    if (eq > quota) {
        uint32_t retained = 0u;
        for (uint32_t j = 0u; j < quota; ++j) {
            retained |= ties & (0u - ties);
            ties &= ties - 1u;
        }
        ties = retained;
    }
    uint32_t selected = accepted | ties;
    while (selected) {
        const uint32_t j = topk_select_fp32::rank_mask_first(selected);
        selected &= selected - 1u;
        const uint32_t p = ((j >> 1) * THREADS + t) * 2u + (j & 1u);
        out[out_pos++] = int(pairs[p].y) + offset;
    }
}

template <uint32_t THREADS>
__device__ __forceinline__ void init_recover_hist(unsigned* row_hist) {
    const unsigned t = threadIdx.x;
    unsigned* ctrl = row_hist + SGLANG_SPLIT_HIST_WORDS;
    for (unsigned i = t; i < 4096u; i += THREADS) row_hist[i] = 0u;
    if (t < SGLANG_SPLIT_CTRL_WORDS) ctrl[t] = (t == 1u || t == 11u) ? 0xffffffffu : 0u;
}

template <uint32_t THREADS, bool DET_MODE>
__device__ __forceinline__ void sample_finish_certified_call(
    TopkSelectArgs a, topk_select_fp32::RowShared<THREADS / 32u, true>& row_smem,
    unsigned count, const uint2* pairs, unsigned row) {
    static_assert(THREADS == 512u);
    if constexpr (DET_MODE) {
        __shared__ topk_select_fp32::R9SortScratch<THREADS> r9;
        finish_certified_bitplane_r9<THREADS, true>(a, row_smem, count, pairs, row, r9);
    } else {
        finish_certified_bitplane<THREADS, false>(a, row_smem, count, pairs, row);
    }
}

template <uint32_t THREADS, bool DET_MODE = true, bool DECODE = true>
__device__ __forceinline__ void sample_finish_certified_body(TopkSelectArgs a) {
    constexpr unsigned WARPS = THREADS / 32u;
    static_assert(THREADS == 512u && WARPS == 16u);
    __shared__ topk_select_fp32::RowShared<WARPS, true> row_smem;
    __shared__ unsigned sm_active[THREADS];
    __shared__ unsigned sm_wcnt[WARPS];
    __shared__ unsigned sm_nactive;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const unsigned min_active = use_bimodal_short_rows(a) ? SGLANG_SAMPLE_CAPACITY : a.topk;
    for (unsigned base = 0u; base < a.batch_size; base += THREADS) {
        const unsigned chunk = min(a.batch_size - base, THREADS);
        bool active = false;
        if (t < chunk) {
            active = topk_select_fp32::resolve_row_length<DECODE>(a, base + t) > min_active;
        }
        const unsigned ballot = __ballot_sync(0xffffffffu, active);
        if (lane == 0u) sm_wcnt[warp] = __popc(ballot);
        __syncthreads();
        if (warp == 0u) {
            unsigned wv = lane < WARPS ? sm_wcnt[lane] : 0u;
        #pragma unroll
            for (unsigned off = 1u; off < WARPS; off <<= 1) {
                const unsigned prev = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += prev;
            }
            if (lane < WARPS) sm_wcnt[lane] = wv;
            if (lane == WARPS - 1u) sm_nactive = wv;
        }
        __syncthreads();
        const unsigned nactive = sm_nactive;
        if (nactive == 0u) continue;
        if (active) {
            const unsigned wbase = warp ? sm_wcnt[warp - 1u] : 0u;
            const unsigned lo_mask = (1u << lane) - 1u;
            sm_active[wbase + __popc(ballot & lo_mask)] = base + t;
        }
        __syncthreads();
        for (unsigned idx = blockIdx.x; idx < nactive; idx += gridDim.x) {
            const unsigned row = sm_active[idx];
            unsigned* meta = sample_meta(a, row);
            if (meta[3] == 0x53485254u) continue;
            if (meta[2]) {
                auto* out = static_cast<int*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
                topk_select_fp32::write_nan_sentinel_cta<int, DECODE>(a, out);
            } else {
                const unsigned count = meta[1];
                if (candidate_count_valid(count, a.topk, SAMPLE_CAP)) {
                    sample_finish_certified_call<THREADS, DET_MODE>(
                        a, row_smem, count, reinterpret_cast<const uint2*>(meta + 8), row);
                } else {
                    if constexpr (DeviceArchTraits::kArchCode == 150)
                        init_recover_hist<THREADS>(split_row_hist(a, row));
                    if (t == 0u) {
                        if constexpr (DeviceArchTraits::kArchCode != 150) {
                            // On 810E a parallel clear raises the hot finish kernel
                            // from 84 to 88 VGPR. Keep it in the failure writer.
                            static_assert(SGLANG_SPLIT_CTRL_WORDS == 16u);
                            constexpr unsigned vectors = SGLANG_SPLIT_HIST_WORDS / 4u;
                            auto* v = reinterpret_cast<uint4*>(split_row_hist(a, row));
                        #pragma unroll 32
                            for (unsigned j = 0; j < vectors + 4u; ++j)
                                v[j] = uint4{0u, j == vectors ? ~0u : 0u, 0u, j == vectors + 2u ? ~0u : 0u};
                        }
                        unsigned* flags = coop_fail_flags<false>(a);
                        flags[row] = 1u;
                        atomicExch(&flags[a.batch_size], 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint4 load_meta_coherent(const unsigned* meta, unsigned (&sm_meta)[4]) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const volatile unsigned* vm = meta;
        sm_meta[0] = vm[0]; sm_meta[1] = vm[1]; sm_meta[2] = vm[2]; sm_meta[3] = vm[7];
    }
    __syncthreads();
    return uint4{sm_meta[0], sm_meta[1], sm_meta[2], sm_meta[3]};
}

template <uint32_t THREADS, bool DET_MODE>
union CollectWorkUnion {
    SplitWorkUnion<THREADS> work;
    std::conditional_t<THREADS == 512u, SplitWorkUnion<THREADS>, topk_select_fp32::R10_8_6_Scratch<1024u>> sort;
};

template <uint32_t THREADS>
union CollectWorkUnion<THREADS, false> {
    SplitWorkUnion<THREADS> work;
};

template <uint32_t THREADS, typename Index, bool FILTER_SHORT = false, unsigned MAX_SAMPLES = 8192u, bool DET_MODE = true>
__device__ void sample_collect_finish_body(TopkSelectArgs a, CollectWorkUnion<THREADS, DET_MODE>& cu, unsigned row, uint32_t split) {
    SplitWorkUnion<THREADS>& u = cu.work;
    unsigned* meta = sample_meta(a, row);
    const unsigned length = topk_select_fp32::resolve_row_length(a, row);
    if constexpr (FILTER_SHORT) {
        if (!RowLengthWindow::above(split).contains(length)) {
            if (threadIdx.x == 0) { meta[3] = 0u; coop_fail_flags<true>(a)[row] = 0u; }
            return;
        }
    }
    const bool valid_len = length > a.topk;
    __shared__ unsigned sm_meta[4];
    sample_pivot_body<THREADS, false, MAX_SAMPLES>(a, u.hist, row, length);
    __syncthreads();
    sample_collect_body<THREADS, true, true>(a, row, length);
    uint4 m1 = load_meta_coherent(meta, sm_meta);
    if (valid_len && !m1.z && m1.y < a.topk && length >= 16384u) {
        __syncthreads();
        sample_pivot_body<THREADS, true, MAX_SAMPLES>(a, u.hist, row, length);
        __syncthreads();
        sample_collect_body<THREADS, true, true>(a, row, length);
        m1 = load_meta_coherent(meta, sm_meta);
    }
    const unsigned count = m1.y;
    const bool invalid = !valid_len || m1.z;
    if (invalid) {
        auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
        bool row_nan = m1.z != 0u;
        if (!row_nan && !topk_decode_skip_short_nan(a)) {
            const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
            bool lane_nan = false;
            for (unsigned col = threadIdx.x; col < length; col += THREADS)
                lane_nan |= is_nan_bits(scores[col]);
            row_nan = __syncthreads_or(lane_nan);
        }
        if (row_nan) {
            topk_select_fp32::write_nan_sentinel_cta<Index>(a, out);
            return;
        }
        const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
        write_short_indices<Index, THREADS>(out, a.topk, length, offset, a.idx_oob_fill_value);
        return;
    }
    if (!candidate_count_valid(count, a.topk, SAMPLE_CAP)) {
        init_recover_hist<THREADS>(meta + 8u);
        if (threadIdx.x == 0) { meta[3] = 1u; coop_fail_flags<true>(a)[row] = 1u; }
        return;
    }
    static_assert(!DET_MODE || THREADS != 1024u || sizeof(CollectWorkUnion<1024u, true>) >= sizeof(topk_select_fp32::R10_8_6_Scratch<1024u>));
    finish_certified_candidates<THREADS, Index, true, DET_MODE>(
        a, u.s, count, reinterpret_cast<const uint2*>(meta + 8), row, reinterpret_cast<unsigned*>(&u));
}

template <uint32_t THREADS, bool DET_MODE = true>
__device__ void recover_count_bins(TopkSelectArgs a, SplitWorkUnion<THREADS>& u,
                                   unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                   unsigned row, unsigned len, unsigned cutoff, bool under,
                                   unsigned part, unsigned nsplits) {
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
    const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
    const unsigned step = nsplits * THREADS * 4u;

    for (unsigned i = t; i < 4096u; i += THREADS) u.hist.hist[i] = 0u;
    __syncthreads();

    unsigned local_min = 0xffffffffu, local_max = 0u;
    constexpr bool det = DET_MODE;
    const auto count_elem = [&](unsigned bits, bool valid) {
        const unsigned cbits = (DET_MODE && det && bits == 0x80000000u) ? 0u : bits;
        const unsigned key = valid ? topk_select_fp32::ordered_key_from_bits(cbits) : 0u;
        const bool active = valid && ((key >= cutoff) != under);
        if (active) {
            local_min = min(local_min, key);
            local_max = max(local_max, key);
        }
        const unsigned bin = active ? recover_bin(cbits, false) : 4096u;
        const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
        if (__all_sync(0xffffffffu, active && bin == b0)) {
            if (lane == 0) atomicAdd(&u.hist.hist[b0], 32u);
        } else if (active) {
            atomicAdd(&u.hist.hist[bin], 1u);
        }
    };
    for (unsigned base = part * THREADS * 4u; base < len; base += step) {
        const unsigned col = base + t * 4u;
        const bool full_vec = base < full;
        const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + col)
                                            : uint4{scores[col], scores[col + 1], scores[col + 2], scores[col + 3]})
                                 : load4(scores, col, len);
        count_elem(v.x, full_vec || col < len);
        count_elem(v.y, full_vec || col + 1u < len);
        count_elem(v.z, full_vec || col + 2u < len);
        count_elem(v.w, full_vec || col + 3u < len);
    }

    local_min = __reduce_min_sync(0xffffffffu, local_min);
    local_max = __reduce_max_sync(0xffffffffu, local_max);
    if (lane == 0) { sm_min[warp] = local_min; sm_max[warp] = local_max; }
    __syncthreads();

}

template <uint32_t THREADS, typename Index, bool VOLATILE_READ = false>
__device__ __forceinline__ void sort_recover_output_r10(
    Index* out, unsigned count, int offset, SplitWorkUnion<THREADS>& u, unsigned max_bound) {
    if (count <= 1u) return;
    __syncthreads();
    if constexpr (THREADS == 512u) {
        if (count <= 2048u && max_bound <= (1u << 24)) {
            static_assert(sizeof(topk_select_fp32::R10_8_6_Scratch<512u>) <= sizeof(SplitWorkUnion<512u>));
            auto& sc = *reinterpret_cast<topk_select_fp32::R10_8_6_Scratch<512u>*>(&u);
            const unsigned t = threadIdx.x;
            const bool vec4_ok = (sizeof(Index) == 4u) && ((count & 3u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
            if (vec4_ok) {
                const unsigned vecs = count >> 2;
                auto* dst4 = reinterpret_cast<uint4*>(sc.buf0);
                const uint32_t uoff = uint32_t(offset);
                if (t < vecs) {
                    uint4 v;
                    if constexpr (VOLATILE_READ) {
                        const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(out) + (t << 2);
                        v = make_uint4(vp[0], vp[1], vp[2], vp[3]);
                    } else {
                        v = reinterpret_cast<const uint4*>(out)[t];
                    }
                    if (uoff != 0u) { v.x -= uoff; v.y -= uoff; v.z -= uoff; v.w -= uoff; }
                    dst4[t] = v;
                }
            } else {
                for (unsigned i = t; i < count; i += THREADS) {
                    Index raw;
                    if constexpr (VOLATILE_READ) {
                        raw = static_cast<const volatile Index*>(out)[i];
                    } else {
                        raw = out[i];
                    }
                    sc.buf0[i] = unsigned(int64_t(raw) - int64_t(offset));
                }
            }
            sc.h0[t] = 0u;
            sc.h0[t + 512u] = 0u;
            __syncthreads();
            topk_select_fp32::sort_indices_r10_8_6_from_buf0<512u, 2048u, Index>(
                sc, count, out, offset, max_bound);
            __syncthreads();
            return;
        }
    }
    sort_selected_output_indices<THREADS, Index, VOLATILE_READ>(out, count, offset, u.s);
}

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__device__ void recover_single_row_m2(TopkSelectArgs a, SplitWorkUnion<THREADS>& u,
                                      unsigned& sm_write, unsigned& sm_count,
                                      unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                      unsigned row) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned len = topk_select_fp32::resolve_row_length(a, row);
    unsigned* meta = sample_meta(a, row);
    const unsigned first = meta[1];
    constexpr bool det = DET_MODE;
    const unsigned cutoff = (!det && meta[0] == 0x80000000u) ? 0x7fffffffu : meta[0];
    const bool under = first < a.topk;
    const unsigned rank = under ? a.topk - first : a.topk;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    recover_count_bins<THREADS, DET_MODE>(a, u, sm_min, sm_max, row, len, cutoff, under, 0u, 1u);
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
    finish_overflow_12bit<THREADS, Index, DET_MODE, false>(a, u.s, u.hist, u.pairs, sm_write, sm_count, sm_min, sm_max,
                                                           scores, out, len, offset, bounds, population, remaining, row);
    if constexpr (DET_MODE) {
        sort_recover_output_r10<THREADS, Index>(out, a.topk, offset, u, a.vocab_size);
    }
}

template <uint32_t THREADS, bool DET_MODE = true>
__device__ void recover_split_hist_reduce(TopkSelectArgs a, SplitWorkUnion<THREADS>& u,
                                          unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                          unsigned row, unsigned len, unsigned cutoff, bool under,
                                          unsigned part, unsigned nsplits,
                                          unsigned* row_hist, unsigned* ctrl) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31u;
    recover_count_bins<THREADS, DET_MODE>(a, u, sm_min, sm_max, row, len, cutoff, under, part, nsplits);
    if (t < 32u) {
        const unsigned cta_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
        const unsigned cta_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
        if (lane == 0 && cta_min <= cta_max) {
            atomicMin(&ctrl[1], cta_min);
            atomicMax(&ctrl[2], cta_max);
        }
    }
    for (unsigned i = t; i < 4096u; i += THREADS) {
        const unsigned v = u.hist.hist[i];
        if (v) atomicAdd(&row_hist[i], v);
    }
}

// Limit stage 2 to eight register-resident pairs per thread at 512 threads.
// Larger buckets use the second histogram instead of a 16-pair register tile.
constexpr unsigned RECOVER_PAIR_CAP = 4096u;

template <uint32_t THREADS>
__device__ void recover_split_select_bucket(SplitWorkUnion<THREADS>& u,
                                            unsigned rank, unsigned cutoff, bool under,
                                            unsigned* row_hist, unsigned* ctrl) {
    const unsigned t = threadIdx.x;
    for (unsigned i = t; i < 4096u; i += THREADS) u.hist.hist[i] = atomicAdd(&row_hist[i], 0u);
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
    if (population > RECOVER_PAIR_CAP && bounds.y - bounds.x > 1u && remaining < population) {
        if (t < BINS) row_hist[t] = 0u;
    }
    if (t == 0) { ctrl[3] = bounds.x; ctrl[4] = bounds.y; ctrl[5] = population; ctrl[6] = remaining; }
}

template <uint32_t THREADS, typename Index, bool DET_MODE = true>
__device__ void recover_split_tail_emit_m2(TopkSelectArgs a, SplitWorkUnion<THREADS>& u,
                                           unsigned& sm_write, unsigned& sm_count,
                                           unsigned (&sm_min)[THREADS / 32], unsigned (&sm_max)[THREADS / 32],
                                           unsigned (&sm_params)[4],
                                           unsigned row, unsigned len, unsigned part, unsigned nsplits,
                                           unsigned* row_hist, unsigned* ctrl) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    unsigned* meta = sample_meta(a, row);
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
    const unsigned full = len / (THREADS * 4u) * (THREADS * 4u);
    const unsigned step = nsplits * THREADS * 4u;

    if (t == 0) {
        sm_params[0] = atomicAdd(&ctrl[3], 0u); sm_params[1] = atomicAdd(&ctrl[4], 0u);
        sm_params[2] = atomicAdd(&ctrl[5], 0u); sm_params[3] = atomicAdd(&ctrl[6], 0u);
    }
    __syncthreads();

    const uint2 bounds = {sm_params[0], sm_params[1]};
    const unsigned population = sm_params[2], remaining = sm_params[3], higher = a.topk - remaining;
    const bool whole = remaining == population, emit_ties = whole || (bounds.y - bounds.x <= 1u);
    constexpr bool det = DET_MODE;
    bool do_final_sort = false;

    if (emit_ties) {
        if constexpr (DET_MODE) {
            for (unsigned base = part * THREADS * 4u; base < len; base += step) {
                const unsigned start = base + t * 4u; const bool full_vec = base < full;
                const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                    : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                         : load4(scores, start, len);
                const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned gm = 0u, em = 0u;
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const bool valid = full_vec || (start + j < len);
                    const unsigned key = valid ? stream_key_from_bits(vals[j], true) : 0u;
                    gm |= unsigned(valid && key >= bounds.y) << j;
                    if (whole) em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
                }
                if (__any_sync(0xffffffffu, gm)) {
                    const uint4 pos = reserve_sample(&ctrl[8], gm); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
                }
                if (whole && __any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&ctrl[9], em); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if ((em >> j) & 1u) out[higher + slots[j]] = Index(start + j) + offset;
                }
            }
            if (!whole && part == 0u) {
                // Only part 0 sequentially scans in ascending column order to pick the first `remaining` ties.
                unsigned eq_collected = 0u;
                for (unsigned base = 0u; base < len && eq_collected < remaining; base += THREADS * 4u) {
                    const unsigned start = base + t * 4u; const bool full_vec = base < full;
                    const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                        : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                             : load4(scores, start, len);
                    const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned em = 0u;
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        const bool valid = full_vec || (start + j < len);
                        const unsigned key = valid ? stream_key_from_bits(vals[j], true) : 0u;
                        em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
                    }
                    const auto p = topk_select_common::block_prefix(sm_min, unsigned(__popc(em)));
                    unsigned slot = eq_collected + p.exclusive;
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        if ((em >> j) & 1u) {
                            if (slot < remaining) out[higher + slot] = Index(start + j) + offset;
                            ++slot;
                        }
                    }
                    eq_collected += p.total;
                }
            }
            __threadfence();
            __syncthreads();
            if (t == 0) sm_count = atomicAdd(&ctrl[10], 1u) + 1u;
            __syncthreads();
            do_final_sort = (sm_count == nsplits);
        } else {
        bool ties_full = false;
        for (unsigned base = part * THREADS * 4u; base < len; base += step) {
            if (!whole && higher == 0u) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&ctrl[9], 0u) : 0u, 0);
                if (cur >= remaining) break;
            }
            const unsigned start = base + t * 4u; const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned gm = 0u, em = 0u;
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool valid = full_vec || (start + j < len);
                const unsigned key = valid ? stream_key_from_bits(vals[j], det) : 0u;
                gm |= unsigned(valid && key >= bounds.y) << j;
                em |= unsigned(valid && key >= bounds.x && key < bounds.y) << j;
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&ctrl[8], gm); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
            if (whole) {
                if (__any_sync(0xffffffffu, em)) {
                    const uint4 pos = reserve_sample(&ctrl[9], em); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if ((em >> j) & 1u) out[higher + slots[j]] = Index(start + j) + offset;
                }
            } else if (!ties_full) {
                const unsigned cur = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&ctrl[9], 0u) : 0u, 0);
                if (cur >= remaining) { ties_full = true; }
                else if (__any_sync(0xffffffffu, em)) {
                    unsigned warp_end;
                    const uint4 pos = reserve_sample(&ctrl[9], em, &warp_end);
                    ties_full = warp_end >= remaining;
                    const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
                #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) if ((em >> j) & 1u) {
                        if (slots[j] < remaining) out[higher + slots[j]] = Index(start + j) + offset;
                    }
                }
            }
        }
        }
    } else if (population <= RECOVER_PAIR_CAP) {
        auto* pairs = reinterpret_cast<uint2*>(meta + 8u);
        for (unsigned base = part * THREADS * 4u; base < len; base += step) {
            const unsigned start = base + t * 4u; const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned keys[4], gm = 0u, em = 0u;
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool valid = full_vec || (start + j < len);
                keys[j] = valid ? stream_key_from_bits(vals[j], det) : 0u;
                gm |= unsigned(valid && keys[j] >= bounds.y) << j;
                em |= unsigned(valid && keys[j] >= bounds.x && keys[j] < bounds.y) << j;
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&ctrl[8], gm); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
            if (__any_sync(0xffffffffu, em)) {
                const uint4 pos = reserve_sample(&ctrl[9], em); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if ((em >> j) & 1u) pairs[slots[j]] = uint2{keys[j], start + j};
            }
        }
        __threadfence();
        __syncthreads();
        if (t == 0) sm_count = atomicAdd(&ctrl[10], 1u) + 1u;
        __syncthreads();
        if (sm_count == nsplits) {
            auto selection = a; selection.topk = remaining; selection.output_index = out + higher; selection.stride_output_index_batch = 0;
            sample_select_direct<THREADS, Index, RECOVER_PAIR_CAP, false, false, true, false, false, DET_MODE>(
                selection, u.s, population, pairs, row);
            if constexpr (DET_MODE) do_final_sort = true;
        }
    } else {
        const unsigned span = bounds.y - bounds.x;
        const unsigned digit_shift = unsigned(max(0, 24 - __clz(span - 1u)));
        for (unsigned b = t; b < BINS; b += THREADS) u.s.hist[b] = 0u;
        __syncthreads();
        unsigned sub_min = 0xffffffffu, sub_max = 0u;
        for (unsigned base = part * THREADS * 4u; base < len; base += step) {
            const unsigned start = base + t * 4u; const bool full_vec = base < full;
            const uint4 v = full_vec ? (aligned ? *reinterpret_cast<const uint4*>(scores + start)
                                                : uint4{scores[start], scores[start + 1], scores[start + 2], scores[start + 3]})
                                     : load4(scores, start, len);
            const unsigned vals[4] = {v.x, v.y, v.z, v.w}; unsigned gm = 0u;
        #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const bool valid = full_vec || (start + j < len);
                const unsigned key = valid ? stream_key_from_bits(vals[j], det) : 0u;
                const bool is_gt = valid && key >= bounds.y;
                const bool is_eq = valid && key >= bounds.x && key < bounds.y;
                gm |= unsigned(is_gt) << j;
                if (is_eq) { sub_min = min(sub_min, key); sub_max = max(sub_max, key); }
                const unsigned bin = is_eq ? ((key - bounds.x) >> digit_shift) : 256u;
                const unsigned b0 = __shfl_sync(0xffffffffu, bin, 0);
                if (__all_sync(0xffffffffu, is_eq && bin == b0)) { if (lane == 0) atomicAdd(&u.s.hist[b0], 32u); }
                else if (is_eq) atomicAdd(&u.s.hist[bin], 1u);
            }
            if (__any_sync(0xffffffffu, gm)) {
                const uint4 pos = reserve_sample(&ctrl[8], gm); const unsigned slots[4] = {pos.x, pos.y, pos.z, pos.w};
            #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) if ((gm >> j) & 1u) out[slots[j]] = Index(start + j) + offset;
            }
        }
        sub_min = __reduce_min_sync(0xffffffffu, sub_min); sub_max = __reduce_max_sync(0xffffffffu, sub_max);
        if (lane == 0) { sm_min[warp] = sub_min; sm_max[warp] = sub_max; }
        __syncthreads();
        if (t < 32u) {
            const unsigned cta_min = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_min[lane] : 0xffffffffu);
            const unsigned cta_max = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_max[lane] : 0u);
            if (lane == 0 && cta_min <= cta_max) { atomicMin(&ctrl[11], cta_min); atomicMax(&ctrl[12], cta_max); }
        }
        if (t < BINS) { const unsigned v = u.s.hist[t]; if (v) atomicAdd(&row_hist[t], v); }
        __threadfence();
        __syncthreads();
        if (t == 0) sm_count = atomicAdd(&ctrl[10], 1u) + 1u;
        __syncthreads();
        if (sm_count == nsplits) {
            if (t < BINS) u.s.hist[t] = atomicAdd(&row_hist[t], 0u);
            __syncthreads();
            select_hist<THREADS, BINS>(u.s, remaining);
            const unsigned digit = u.s.threshold, next_remaining = remaining - u.s.above, next_pop = u.s.equal;
            const unsigned previous_hi = bounds.y;
            uint2 next_bounds{bounds.x + (digit << digit_shift), 0u};
            next_bounds.y = next_bounds.x + min(previous_hi - next_bounds.x, 1u << digit_shift);
            const unsigned actual_min = atomicAdd(&ctrl[11], 0u), actual_max = atomicAdd(&ctrl[12], 0u);
            if (actual_min <= actual_max) {
                next_bounds.x = max(next_bounds.x, actual_min);
                if (actual_max < 0xffffffffu) next_bounds.y = min(next_bounds.y, actual_max + 1u);
            }
            __syncthreads();
            finish_overflow_12bit<THREADS, Index, DET_MODE, false>(a, u.s, u.hist, u.pairs, sm_write, sm_count, sm_min, sm_max,
                                                                   scores, out, len, offset, next_bounds, next_pop, next_remaining, row,
                                                                   higher, previous_hi);
            if constexpr (DET_MODE) do_final_sort = true;
        }
    }
    if constexpr (DET_MODE) {
        if (do_final_sort) {
            if (!emit_ties) __threadfence();
            sort_recover_output_r10<THREADS, Index, true>(out, a.topk, offset, u, a.vocab_size);
        }
    }
}

__device__ __forceinline__ unsigned compact_failed_rows(
    const unsigned* flags, unsigned base, unsigned batch_size, unsigned* failed_chunk) {
    __shared__ unsigned nf_shared;
    __shared__ uint8_t is_fail[256];
    const unsigned t = threadIdx.x;
    const unsigned chunk_size = min(batch_size - base, 256u);
    bool my_failed = false;
    if (t < chunk_size) {
        my_failed = (flags[base + t] != 0u);
        is_fail[t] = my_failed ? 1u : 0u;
    }
    if (!__syncthreads_or(my_failed)) return 0u;
    if (t == 0) {
        unsigned nf = 0u;
        for (unsigned r = 0; r < chunk_size; ++r)
            if (is_fail[r]) failed_chunk[nf++] = base + r;
        nf_shared = nf;
    }
    __syncthreads();
    return nf_shared;
}

template <uint32_t THREADS, bool IN_PLACE, bool DET_MODE = true>
__device__ __forceinline__ void sample_recover_m2_single_body(TopkSelectArgs a) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x;
    const unsigned* flags = coop_fail_flags<IN_PLACE>(a);
    if constexpr (!IN_PLACE) {
        if (flags[a.batch_size] == 0u) {
            return;
        }
    } else {
        bool any_fail = false;
        for (unsigned r = t; r < a.batch_size; r += THREADS) any_fail |= (flags[r] != 0u);
        if (!__syncthreads_or(any_fail)) {
            return;
        }
    }

    __shared__ SplitWorkUnion<THREADS> u;
    __shared__ unsigned sm_write, sm_count, sm_min[WARPS], sm_max[WARPS];
    __shared__ unsigned failed_chunk[256];

    for (unsigned base = 0u; base < a.batch_size; base += 256u) {
        const unsigned nf = compact_failed_rows(flags, base, a.batch_size, failed_chunk);
        if (!nf) continue;
        for (unsigned ri = blockIdx.x; ri < nf; ri += gridDim.x) {
            recover_single_row_m2<THREADS, int, DET_MODE>(
                a, u, sm_write, sm_count, sm_min, sm_max, failed_chunk[ri]);
            __syncthreads();
        }
    }
}

// Assign the same failed rows and stripes in both kernels. A row that
// cannot use two CTAs is fully handled by stage 1.
struct RecoverTail {
    unsigned single_end, row, len, my_split, eff_splits;
};

__device__ __forceinline__ RecoverTail recover_tail(TopkSelectArgs a, const unsigned* failed, unsigned nf) {
    const unsigned tail_nf = nf % gridDim.x;
    const bool use_split_tail = (tail_nf > 0u) && (tail_nf * 2u <= gridDim.x);
    if (!use_split_tail) return {nf, 0u, 0u, 0u, 0u};

    const unsigned base_q = gridDim.x / tail_nf;
    const unsigned rem = gridDim.x % tail_nf;
    const unsigned big_ctas = rem * (base_q + 1u);
    unsigned tail_ri, my_split, my_nsplits;
    if (blockIdx.x < big_ctas) {
        tail_ri = blockIdx.x / (base_q + 1u);
        my_split = blockIdx.x % (base_q + 1u);
        my_nsplits = base_q + 1u;
    } else {
        const unsigned off = blockIdx.x - big_ctas;
        tail_ri = rem + off / base_q;
        my_split = off % base_q;
        my_nsplits = base_q;
    }
    const unsigned fr = failed[nf - tail_nf + tail_ri];
    const unsigned len = topk_select_fp32::resolve_row_length(a, fr);
    const unsigned width_cap = max(1u, len / 16384u);
    const unsigned eff_splits = min(my_nsplits, width_cap);

    return {nf - tail_nf, fr, len, my_split, eff_splits};
}

template <uint32_t THREADS, bool IN_PLACE, bool EMIT, bool DET_MODE = true>
__device__ __forceinline__ void sample_recover_m2_split_body(TopkSelectArgs a) {
    constexpr unsigned WARPS = THREADS / 32;
    const unsigned t = threadIdx.x;
    const unsigned* flags = coop_fail_flags<IN_PLACE>(a);
    static_assert(!IN_PLACE);
    if (!flags[a.batch_size]) return;

    __shared__ SplitWorkUnion<THREADS> u;
    __shared__ unsigned sm_write, sm_count, sm_min[WARPS], sm_max[WARPS], sm_params[4];
    __shared__ unsigned failed_chunk[256];

    for (unsigned base = 0u; base < a.batch_size; base += 256u) {
        const unsigned nf = compact_failed_rows(flags, base, a.batch_size, failed_chunk);
        if (!nf) continue;
        const auto [single_end, fr, len, my_split, eff_splits] = recover_tail(a, failed_chunk, nf);
        if constexpr (!EMIT) {
            for (unsigned ri = blockIdx.x; ri < single_end; ri += gridDim.x) {
                recover_single_row_m2<THREADS, int, DET_MODE>(a, u, sm_write, sm_count, sm_min, sm_max, failed_chunk[ri]);
                __syncthreads();
            }
        }
        if (my_split >= eff_splits) continue;
        if (eff_splits == 1u) {
            if constexpr (!EMIT) {
                recover_single_row_m2<THREADS, int, DET_MODE>(a, u, sm_write, sm_count, sm_min, sm_max, fr);
                __syncthreads();
            }
            continue;
        }

        unsigned* meta = sample_meta(a, fr);
        unsigned* row_hist = split_row_hist(a, fr);
        unsigned* ctrl = row_hist + SGLANG_SPLIT_HIST_WORDS;
        if constexpr (EMIT) {
            recover_split_tail_emit_m2<THREADS, int, DET_MODE>(
                a, u, sm_write, sm_count, sm_min, sm_max, sm_params,
                fr, len, my_split, eff_splits, row_hist, ctrl);
        } else {
            const unsigned first = meta[1];
            constexpr bool det = DET_MODE;
            const unsigned cutoff = (!det && meta[0] == 0x80000000u) ? 0x7fffffffu : meta[0];
            const bool under = first < a.topk;
            const unsigned rank = under ? a.topk - first : a.topk;
            recover_split_hist_reduce<THREADS, DET_MODE>(a, u, sm_min, sm_max, fr, len, cutoff, under,
                                               my_split, eff_splits, row_hist, ctrl);
            // Publish every lane's updates before counting this CTA. Only the
            // last CTA selects the bucket. The launch boundary publishes it.
            __threadfence();
            __syncthreads();
            if (t == 0) sm_count = atomicAdd(&meta[5], 1u) + 1u;
            __syncthreads();
            if (sm_count == eff_splits)
                recover_split_select_bucket<THREADS>(u, rank, cutoff, under, row_hist, ctrl);
        }
        __syncthreads();
    }
}

}  // namespace detail

template <uint32_t THREADS, unsigned MAX_SAMPLES = 16384u, bool DET_MODE = true, bool DECODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void sample_pivot(TopkSelectArgs a) {
    detail::sample_pivot<THREADS, MAX_SAMPLES, DET_MODE, DECODE>(a);
}

template <uint32_t THREADS, bool LOCAL, bool PAIRED_LOADS = true>
__global__ __launch_bounds__(THREADS, 1) void sample_collect(TopkSelectArgs a) {
    detail::sample_collect_body<THREADS, LOCAL, PAIRED_LOADS>(a);
}

template <uint32_t THREADS, bool PAIRED_LOADS = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, THREADS <= 512 ? 4 : 2) void sample_collect_balanced(TopkSelectArgs a) {
    detail::sample_collect_balanced_body<THREADS, PAIRED_LOADS>(a);
}

template <uint32_t THREADS, bool DET_MODE = true, bool DECODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void sample_finish_certified(TopkSelectArgs a) {
    detail::sample_finish_certified_body<THREADS, DET_MODE, DECODE>(a);
}

template <typename Index, SampleCollectSpec Spec, bool DET_MODE = true>
__global__ __launch_bounds__(Spec.threads, 1) void sample_collect_finish(TopkSelectArgs a, uint32_t split) {
    __shared__ detail::CollectWorkUnion<Spec.threads, DET_MODE> cu;
    detail::sample_collect_finish_body<Spec.threads, Index, Spec.filter_short, Spec.max_samples, DET_MODE>(a, cu, blockIdx.x, split);
}


template <uint32_t THREADS, bool IN_PLACE, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void sample_recover_m2_stage1(TopkSelectArgs a) {
    detail::sample_recover_m2_split_body<THREADS, IN_PLACE, false, DET_MODE>(a);
}

template <uint32_t THREADS, bool IN_PLACE, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void sample_recover_m2_stage2(TopkSelectArgs a) {
    detail::sample_recover_m2_split_body<THREADS, IN_PLACE, true, DET_MODE>(a);
}

template <uint32_t THREADS, bool IN_PLACE, bool DET_MODE = true>
__global__ PPU_FP32_LAUNCH_BOUNDS(THREADS, 2) void sample_recover_m2_single(TopkSelectArgs a) {
    detail::sample_recover_m2_single_body<THREADS, IN_PLACE, DET_MODE>(a);
}

}  // namespace indexer
