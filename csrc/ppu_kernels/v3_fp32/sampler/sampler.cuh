#pragma once

#include "../topk_arch_traits.cuh"
#include "../topk_select_common.cuh"
#include "ppu_kernels/utils.cuh"

#include "ppu_kernels/compat_cub.cuh"
#include <kerutils/device/device.cuh>
#include <cassert>
#include <climits>
#include <type_traits>

namespace topk_select_fp32::sampler {

using topk_select_common::census_key;
using topk_select_common::is_nan_bits;

constexpr uint64_t INVALID_PAIR = (uint64_t(0xff800000u) << 32) | uint32_t(INT_MAX);

__device__ __forceinline__ uint4 load_tail(const uint32_t* input, uint32_t column, uint32_t width) {
    constexpr uint32_t minus_infinity = 0xff800000u;
    if (column + 3 < width) return *reinterpret_cast<const uint4*>(input + column);
    return make_uint4(column < width ? input[column] : minus_infinity,
                      column + 1 < width ? input[column + 1] : minus_infinity,
                      column + 2 < width ? input[column + 2] : minus_infinity,
                      minus_infinity);
}

using topk_select_fp32::sampler_column;

__device__ __forceinline__ void signal_nan(const TopkSelectArgs& args, uint32_t row, uint32_t out_index_bytes) {
    if (threadIdx.x != 0) return;
    if (args.abort_when_nan_found) {
        kerutils::trap();
    } else if (out_index_bytes == 8u) {
        static_cast<int64_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    } else {
        static_cast<int32_t*>(args.output_index)[uint64_t(row) * args.stride_output_index_batch] = 0x3f3f3f3f;
    }
}

__device__ __forceinline__ void write_value_index_ptr(
    void* indices, uint32_t* values, uint32_t pos, uint32_t col, uint32_t bits,
    int64_t offset, uint32_t out_index_bytes) {
    if (out_index_bytes == 8u) {
        static_cast<int64_t*>(indices)[pos] = int64_t(col) + offset;
    } else {
        static_cast<int32_t*>(indices)[pos] = int32_t(int64_t(col) + offset);
    }
    values[pos] = bits;
}

__device__ __forceinline__ void write_value_index_dyn(
    const TopkSelectArgs& args, uint32_t row, uint32_t pos, uint32_t col, uint32_t bits,
    uint32_t out_index_bytes) {
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    if (out_index_bytes == 8u) {
        auto* indices = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        indices[pos] = int64_t(col) + offset;
    } else {
        auto* indices = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
        indices[pos] = int32_t(int64_t(col) + offset);
    }
    values[pos] = bits;
}

// Shared deterministic tie-break helpers for striped BlockRadixSort outputs (bucket & pivot paths):
// 1. `detect_smem_tie_needed`: checks cross-warp ties or runs >= 3 using warp-edge SMEM buffer.
// 2. `resolve_inwarp_pair_tie`: resolves isolated in-warp length-2 ties in registers (0 SMEM).
// 3. `sort_short_tie_runs_smem`: parallel in-place insertion sort for disjoint SMEM tie runs <= 64.
template<uint32_t THREADS, uint32_t ITEMS>
__device__ __forceinline__ bool detect_smem_tie_needed(
    const uint32_t (&keys)[ITEMS], uint32_t count, uint32_t* sm_edge) {
    constexpr uint32_t WARPS = THREADS / 32u;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    #pragma unroll
    for (uint32_t j = 0u; j < ITEMS; ++j) {
        if (lane == 31u) sm_edge[j * WARPS + warp] = keys[j];
    }
    __syncthreads();
    bool need_smem = false;
    #pragma unroll
    for (uint32_t j = 0u; j < ITEMS; ++j) {
        const uint32_t i = threadIdx.x + j * THREADS;
        const uint32_t shfl_prev = __shfl_up_sync(0xffffffffu, keys[j], 1);
        const uint32_t shfl_next = __shfl_down_sync(0xffffffffu, keys[j], 1);
        const uint32_t prev_key = (lane > 0u)
            ? shfl_prev
            : ((warp > 0u) ? sm_edge[j * WARPS + warp - 1u]
                           : ((j > 0u) ? sm_edge[(j - 1u) * WARPS + (WARPS - 1u)] : 0u));
        const bool eq_prev = (i > 0u) && (i < count) && (keys[j] == prev_key);
        const bool eq_next = (lane < 31u) && (i + 1u < count) && (keys[j] == shfl_next);
        need_smem |= (lane == 0u && eq_prev) || (eq_prev && eq_next);
    }
    return __syncthreads_or(need_smem);
}

__device__ __forceinline__ uint32_t resolve_inwarp_pair_tie(
    uint32_t key_j, uint32_t col_j, uint32_t i, uint32_t count) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t prev_k = __shfl_up_sync(0xffffffffu, key_j, 1);
    const uint32_t next_k = __shfl_down_sync(0xffffffffu, key_j, 1);
    const uint32_t prev_c = __shfl_up_sync(0xffffffffu, col_j, 1);
    const uint32_t next_c = __shfl_down_sync(0xffffffffu, col_j, 1);
    const bool eq_p = (lane > 0u) && (i < count) && (key_j == prev_k);
    const bool eq_n = (lane < 31u) && (i + 1u < count) && (key_j == next_k);
    return eq_n ? min(col_j, next_c) : (eq_p ? max(prev_c, col_j) : col_j);
}

template<uint32_t THREADS, uint32_t ITEMS>
__device__ __forceinline__ bool sort_short_tie_runs_smem(
    const uint32_t* tie_keys, uint32_t* tie_cols, uint32_t count, uint32_t emit) {
    bool long_run = false;
    #pragma unroll
    for (uint32_t j = 0u; j < ITEMS; ++j) {
        const uint32_t i = threadIdx.x + j * THREADS;
        if (i < emit && (i == 0u || tie_keys[i] != tie_keys[i - 1u]) &&
            (i + 1u < count && tie_keys[i + 1u] == tie_keys[i])) {
            uint32_t rhi = i + 1u;
            while (rhi < count && tie_keys[rhi] == tie_keys[i] && (rhi - i) <= 64u) ++rhi;
            if (rhi - i > 64u) {
                long_run = true;
            } else if (rhi - i == 2u) {
                const uint32_t c0 = tie_cols[i];
                const uint32_t c1 = tie_cols[i + 1u];
                if (c0 > c1) { tie_cols[i] = c1; tie_cols[i + 1u] = c0; }
            } else {
                for (uint32_t a = i + 1u; a < rhi; ++a) {
                    const uint32_t v = tie_cols[a];
                    uint32_t b = a;
                    while (b > i && tie_cols[b - 1u] > v) {
                        tie_cols[b] = tie_cols[b - 1u];
                        --b;
                    }
                    tie_cols[b] = v;
                }
            }
        }
    }
    return long_run;
}

// Ultra-fast 1-barrier-per-(16*THREADS)-elements coalesced uint4 forward scan with early exit.
// Uses single-instruction `(bits & equal_mask) == raw_pivot` matching and double-buffered SMEM
// (`2 * (THREADS / 32)` uint32_t entries) for 1 CTA barrier per 4,096 elements (256 threads).
template<uint32_t THREADS, typename EmitFn>
__device__ __forceinline__ void scan_emit_equal_4stripe(
    const uint32_t* scores, uint32_t width, uint32_t target_key, uint32_t need,
    uint32_t* ws, EmitFn on_match) {
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t STRIPE = THREADS * 4u;
    constexpr uint32_t CHUNK = STRIPE * 4u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
    const uint32_t raw_pivot = (target_key >= 0x80000000u) ? (target_key ^ 0x80000000u) : ~target_key;
    const uint32_t equal_mask = (raw_pivot == 0u) ? 0x7fffffffu : 0xffffffffu;
    const bool is_zero = raw_pivot == 0u;
    uint32_t eq_so_far = 0u;
    uint32_t sbuf = 0u;
    uint32_t base = 0u;
    if (need <= STRIPE && width > 0u) {
        // Fast single-stripe probe for clustered head ties (e.g. kth_eq < 1024): avoids 4x over-read.
        const uint32_t col0 = tid * 4u;
        uint32_t m0 = 0u;
        if (aligned && col0 + 3u < width) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(scores + col0);
            m0 = uint32_t((v0.x & equal_mask) == raw_pivot) |
                 (uint32_t((v0.y & equal_mask) == raw_pivot) << 1) |
                 (uint32_t((v0.z & equal_mask) == raw_pivot) << 2) |
                 (uint32_t((v0.w & equal_mask) == raw_pivot) << 3);
        } else if (col0 < width) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col0 + j < width && (scores[col0 + j] & equal_mask) == raw_pivot) m0 |= 1u << j;
            }
        }
        const uint32_t c0 = uint32_t(__popc(m0));
        const uint32_t inc0 = warp_level_inclusive_prefix_sum(c0);
        uint32_t* w0 = ws;
        if (lane == 31u) w0[warp] = inc0;
        __syncthreads();
        const uint32_t v0 = lane < WARPS ? w0[lane] : 0u;
        sbuf = 1u;
        const uint32_t tot0 = __reduce_add_sync(0xffffffffu, v0);
        if (tot0 > 0u) {
            uint32_t pos = __reduce_add_sync(0xffffffffu, lane < warp ? v0 : 0u) + inc0 - c0;
            uint32_t cur = m0;
            while (cur) {
                const uint32_t e = uint32_t(__ffs(cur) - 1);
                cur &= cur - 1u;
                if (pos < need) {
                    const uint32_t col = col0 + e;
                    on_match(pos, col, is_zero ? scores[col] : raw_pivot);
                }
                ++pos;
            }
            eq_so_far = min(tot0, need);
        }
        base = STRIPE;
    }
    for (; base < width && eq_so_far < need; base += CHUNK) {
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        if (aligned && base + CHUNK <= width) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(scores + base + 0u * STRIPE + tid * 4u);
            const uint4 v1 = *reinterpret_cast<const uint4*>(scores + base + 1u * STRIPE + tid * 4u);
            const uint4 v2 = *reinterpret_cast<const uint4*>(scores + base + 2u * STRIPE + tid * 4u);
            const uint4 v3 = *reinterpret_cast<const uint4*>(scores + base + 3u * STRIPE + tid * 4u);
            m0 = uint32_t((v0.x & equal_mask) == raw_pivot) |
                 (uint32_t((v0.y & equal_mask) == raw_pivot) << 1) |
                 (uint32_t((v0.z & equal_mask) == raw_pivot) << 2) |
                 (uint32_t((v0.w & equal_mask) == raw_pivot) << 3);
            m1 = uint32_t((v1.x & equal_mask) == raw_pivot) |
                 (uint32_t((v1.y & equal_mask) == raw_pivot) << 1) |
                 (uint32_t((v1.z & equal_mask) == raw_pivot) << 2) |
                 (uint32_t((v1.w & equal_mask) == raw_pivot) << 3);
            m2 = uint32_t((v2.x & equal_mask) == raw_pivot) |
                 (uint32_t((v2.y & equal_mask) == raw_pivot) << 1) |
                 (uint32_t((v2.z & equal_mask) == raw_pivot) << 2) |
                 (uint32_t((v2.w & equal_mask) == raw_pivot) << 3);
            m3 = uint32_t((v3.x & equal_mask) == raw_pivot) |
                 (uint32_t((v3.y & equal_mask) == raw_pivot) << 1) |
                 (uint32_t((v3.z & equal_mask) == raw_pivot) << 2) |
                 (uint32_t((v3.w & equal_mask) == raw_pivot) << 3);
        } else {
            auto load_s = [&](uint32_t s) -> uint32_t {
                const uint32_t col0 = base + s * STRIPE + tid * 4u;
                uint32_t ms = 0u;
                if (aligned && col0 + 3u < width) {
                    const uint4 v = *reinterpret_cast<const uint4*>(scores + col0);
                    ms = uint32_t((v.x & equal_mask) == raw_pivot) |
                         (uint32_t((v.y & equal_mask) == raw_pivot) << 1) |
                         (uint32_t((v.z & equal_mask) == raw_pivot) << 2) |
                         (uint32_t((v.w & equal_mask) == raw_pivot) << 3);
                } else if (col0 < width) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (col0 + j < width && (scores[col0 + j] & equal_mask) == raw_pivot) ms |= 1u << j;
                    }
                }
                return ms;
            };
            m0 = load_s(0u); m1 = load_s(1u); m2 = load_s(2u); m3 = load_s(3u);
        }
        const uint32_t p0123 = uint32_t(__popc(m0)) | (uint32_t(__popc(m1)) << 8) |
                               (uint32_t(__popc(m2)) << 16) | (uint32_t(__popc(m3)) << 24);
        const uint32_t inc0 = warp_level_inclusive_prefix_sum(p0123);
        uint32_t* w0 = ws + sbuf * WARPS;
        if (lane == 31u) w0[warp] = inc0;
        __syncthreads();
        const uint32_t v0 = lane < WARPS ? w0[lane] : 0u;
        sbuf ^= 1u;
        const uint32_t l0 = inc0 - p0123;
        const bool lt = lane < warp;
        const uint32_t a02 = v0 & 0x00ff00ffu, a13 = (v0 >> 8) & 0x00ff00ffu;
        const uint32_t wp02 = __reduce_add_sync(0xffffffffu, lt ? a02 : 0u);
        const uint32_t pt02 = __reduce_add_sync(0xffffffffu, a02);
        const uint32_t wp13 = __reduce_add_sync(0xffffffffu, lt ? a13 : 0u);
        const uint32_t pt13 = __reduce_add_sync(0xffffffffu, a13);
        auto emit_s = [&](uint32_t s, uint32_t cur, uint32_t b_s, uint32_t t_s) {
            if (eq_so_far >= need || t_s == 0u) return;
            uint32_t pos = eq_so_far + b_s;
            const uint32_t col0 = base + s * STRIPE + tid * 4u;
            while (cur) {
                const uint32_t e = uint32_t(__ffs(cur) - 1);
                cur &= cur - 1u;
                if (pos < need) {
                    const uint32_t col = col0 + e;
                    on_match(pos, col, is_zero ? scores[col] : raw_pivot);
                }
                ++pos;
            }
            eq_so_far += min(t_s, need - eq_so_far);
        };
        emit_s(0u, m0, (wp02 & 65535u) + (l0 & 255u),        pt02 & 65535u);
        emit_s(1u, m1, (wp13 & 65535u) + ((l0 >> 8) & 255u), pt13 & 65535u);
        emit_s(2u, m2, (wp02 >> 16)    + ((l0 >> 16) & 255u),pt02 >> 16);
        emit_s(3u, m3, (wp13 >> 16)    + (l0 >> 24),         pt13 >> 16);
    }
}

struct RowScores {
    const uint32_t* scores;
    uint32_t width;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
        const uint32_t vec_end = aligned ? (width & ~3u) : 0u;
        for (uint32_t col = 4u * threadIdx.x; col < vec_end; col += 4u * Threads) {
            const uint4 v = *reinterpret_cast<const uint4*>(scores + col);
            visit(v.x, col);
            visit(v.y, col + 1);
            visit(v.z, col + 2);
            visit(v.w, col + 3);
        }
        for (uint32_t col = vec_end + threadIdx.x; col < width; col += Threads) visit(scores[col], col);
    }
};

template<typename Reader>
struct SavedCandidates {
    Reader read;
    uint32_t size;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        for (uint32_t pos = threadIdx.x; pos < size; pos += Threads) {
            const uint64_t pair = read[pos];
            visit(uint32_t(pair >> 32), uint32_t(pair));
        }
    }
};

template<typename Mask, typename Column>
struct FlaggedCandidates {
    const uint32_t* scores;
    const Mask* flags;
    uint32_t words;
    Column column;

    template<uint32_t Threads, typename Visit>
    __device__ __forceinline__ void visit(Visit visit) const {
        for (uint32_t word = threadIdx.x; word < words; word += Threads) {
            for (uint32_t flags_left = flags[word]; flags_left; flags_left &= flags_left - 1) {
                const uint32_t col = column(word, __ffs(flags_left) - 1);
                visit(scores[col], col);
            }
        }
    }
};

struct LowVgprRecovery {
    static constexpr uint32_t THREADS = 512;
    static constexpr uint32_t WARPS = THREADS / 32;

    struct Shared {
        uint32_t bins[4096];
        uint32_t warp_cnt[WARPS];
        uint32_t prefix, rank, higher, ties;
        uint32_t min_k, max_k, threshold, total_ties, col_prefix, col_threshold;
    };

    __device__ __forceinline__ static void hist_add_coalesced(uint32_t* bins, uint32_t bin) {
        const uint32_t active = __activemask();
        const uint32_t peers = __match_any_sync(active, bin);
        if ((threadIdx.x & 31u) == uint32_t(__ffs(peers) - 1)) {
            atomicAdd(&bins[bin], uint32_t(__popc(peers)));
        }
    }

    __device__ __forceinline__ static void find_bin_asc_4096(Shared& shared, uint32_t shift) {
        constexpr uint32_t PER_THREAD = 4096u / THREADS;
        const uint32_t tid = threadIdx.x;
        const uint32_t cur_rank = shared.rank;
        uint32_t sum = 0u;
        #pragma unroll 1
        for (uint32_t j = 0u; j < PER_THREAD; ++j) {
            sum += shared.bins[tid * PER_THREAD + j];
        }
        const auto p = topk_select_common::block_prefix(shared.warp_cnt, sum);
        if (p.exclusive < cur_rank && cur_rank <= p.exclusive + sum) {
            uint32_t rem = cur_rank - p.exclusive;
            #pragma unroll 1
            for (uint32_t j = 0u; j < PER_THREAD; ++j) {
                const uint32_t d = tid * PER_THREAD + j;
                const uint32_t c = shared.bins[d];
                if (rem <= c) {
                    shared.col_prefix |= d << shift;
                    shared.rank = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    template<uint32_t NumBins>
    __device__ __forceinline__ static void find_bin_desc(Shared& shared, uint32_t shift) {
        constexpr uint32_t PER_THREAD = NumBins / THREADS;
        const uint32_t tid = threadIdx.x;
        const uint32_t cur_rank = shared.rank;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < PER_THREAD; ++j) {
            sum += shared.bins[NumBins - 1u - (tid * PER_THREAD + j)];
        }
        const auto p = topk_select_common::block_prefix(shared.warp_cnt, sum);
        if (p.exclusive < cur_rank && cur_rank <= p.exclusive + sum) {
            uint32_t rem = cur_rank - p.exclusive;
            #pragma unroll
            for (uint32_t j = 0u; j < PER_THREAD; ++j) {
                const uint32_t d = NumBins - 1u - (tid * PER_THREAD + j);
                const uint32_t c = shared.bins[d];
                if (rem <= c) {
                    shared.prefix |= d << shift;
                    shared.rank = rem;
                    shared.total_ties = c;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    __device__ __forceinline__ static void sort_and_emit(
        const TopkSelectArgs& args, Shared& shared, uint32_t row, uint32_t out_index_bytes,
        uint64_t* buf0, uint64_t* buf1) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t lower_mask = (1u << lane) - 1u;
        const uint32_t k = args.topk;
        if (k == 0u) return;
        const uint32_t chunk = (k + WARPS - 1u) / WARPS;
        const uint32_t w_begin = min(warp * chunk, k);
        const uint32_t w_end = min(w_begin + chunk, k);
        uint32_t* my_hist = shared.bins + warp * 256u;
        const bool det = topk_increase(args);
        const uint32_t start_pass = det ? 0u : 3u;
        const uint32_t end_pass = args.sorted_value ? 7u : 3u;

        // Compute bit-variation masks once so constant bytes (ties, small vocab) skip passes completely.
        const uint64_t p0 = buf0[0];
        const uint32_t col0 = uint32_t(p0) & 0x7fffffffu;
        const uint32_t key0 = uint32_t(p0 >> 32);
        uint32_t l_col_or = 0u, l_key_or = 0u;
        for (uint32_t i = tid; i < k; i += THREADS) {
            const uint64_t pr = buf0[i];
            l_col_or |= (uint32_t(pr) & 0x7fffffffu) ^ col0;
            l_key_or |= uint32_t(pr >> 32) ^ key0;
        }
        #pragma unroll
        for (uint32_t d = 16u; d; d >>= 1) {
            l_col_or |= __shfl_xor_sync(0xffffffffu, l_col_or, d);
            l_key_or |= __shfl_xor_sync(0xffffffffu, l_key_or, d);
        }
        if (tid == 0u) { shared.min_k = 0u; shared.max_k = 0u; }
        __syncthreads();
        if (lane == 0u) {
            atomicOr(&shared.min_k, l_col_or);
            atomicOr(&shared.max_k, l_key_or);
        }
        __syncthreads();
        const uint32_t col_diff = shared.min_k;
        const uint32_t key_diff = shared.max_k;

        auto digit_of = [&](uint64_t pair, uint32_t pass) -> uint32_t {
            if (pass < 3u) {
                return ((uint32_t(pair) & 0x7fffffffu) >> (pass * 8u)) & 255u;
            }
            return 255u - ((uint32_t(pair >> 32) >> ((pass - 3u) * 8u)) & 255u);
        };

        uint32_t executed = 0u;
        #pragma unroll 1
        for (uint32_t pass = start_pass; pass < end_pass; ++pass) {
            if (pass < 3u) {
                if (((col_diff >> (pass * 8u)) & 0xffu) == 0u) continue;
            } else {
                if (((key_diff >> ((pass - 3u) * 8u)) & 0xffu) == 0u) continue;
            }
            const uint64_t* src = (executed & 1u) ? buf1 : buf0;
            uint64_t* dst = (executed & 1u) ? buf0 : buf1;
            ++executed;
            for (uint32_t i = tid; i < 4096u; i += THREADS) shared.bins[i] = 0u;
            __syncthreads();
            for (uint32_t i = w_begin + lane; i < w_end; i += 32u) {
                hist_add_coalesced(my_hist, digit_of(src[i], pass));
            }
            __syncthreads();
            uint32_t total_d = 0u;
            if (tid < 256u) {
                #pragma unroll 1
                for (uint32_t w = 0u; w < WARPS; ++w) total_d += shared.bins[w * 256u + tid];
            }
            const auto p = topk_select_common::block_prefix(shared.warp_cnt, total_d);
            if (tid < 256u) {
                uint32_t cur = p.exclusive;
                #pragma unroll 1
                for (uint32_t w = 0u; w < WARPS; ++w) {
                    const uint32_t c = shared.bins[w * 256u + tid];
                    shared.bins[w * 256u + tid] = cur;
                    cur += c;
                }
            }
            __syncthreads();
            for (uint32_t base = w_begin; base < w_end; base += 32u) {
                const uint32_t idx = base + lane;
                const bool active = idx < w_end;
                const uint64_t pair = active ? src[idx] : 0ull;
                const uint32_t d = active ? digit_of(pair, pass) : 0u;
                const uint32_t m = __match_any_sync(0xffffffffu, active ? d : 0xffffffffu);
                const uint32_t eq = active ? m : 0u;
                const uint32_t rk = uint32_t(__popc(eq & lower_mask));
                const uint32_t pv = active ? my_hist[d] : 0u;
                __syncwarp();
                if (active && rk == 0u) my_hist[d] = pv + uint32_t(__popc(eq));
                __syncwarp();
                if (active) dst[pv + rk] = pair;
            }
            __syncthreads();
        }
        const uint64_t* out_buf = (executed & 1u) ? buf1 : buf0;
        for (uint32_t pos = tid; pos < k; pos += THREADS) {
            const uint64_t pair = out_buf[pos];
            const uint32_t key = uint32_t(pair >> 32);
            const uint32_t lo = uint32_t(pair);
            const uint32_t col = det ? (lo & 0x7fffffffu) : lo;
            const uint32_t raw = (det && (lo & 0x80000000u))
                ? 0x80000000u
                : (key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
            write_value_index_dyn(args, row, pos, col, raw, out_index_bytes);
        }
        __syncthreads();
    }

    template<typename Candidates>
    __device__ __forceinline__ static bool collect_only(const TopkSelectArgs& args, Shared& shared,
                                                        uint32_t row, uint32_t out_index_bytes,
                                                        const Candidates& candidates,
                                                        uint64_t* buf0) {
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        if (tid == 0u) {
            shared.prefix = 0u;
            shared.rank = args.topk;
            shared.higher = 0u;
            shared.ties = 0u;
            shared.min_k = 0xffffffffu;
            shared.max_k = 0u;
            shared.threshold = 0u;
            shared.total_ties = 0u;
            shared.col_prefix = 0u;
            shared.col_threshold = 0xffffffffu;
        }
        for (uint32_t i = tid; i < 4096u; i += THREADS) shared.bins[i] = 0u;
        __syncthreads();

        // Pass 1: 12-bit coarse histogram (4096 bins).
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
            const uint32_t key = canonical_key_from_bits(bits);
            hist_add_coalesced(shared.bins, key >> 20);
        });
        __syncthreads();
        find_bin_desc<4096u>(shared, 20u);

        // Pass 2: 10-bit mid histogram + [min_k, max_k] early exit for ties.
        const uint32_t prefix0 = shared.prefix;
        for (uint32_t i = tid; i < 1024u; i += THREADS) shared.bins[i] = 0u;
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
            const uint32_t key = canonical_key_from_bits(bits);
            if ((key & 0xfff00000u) == prefix0) {
                hist_add_coalesced(shared.bins, (key >> 10) & 1023u);
                lmin = min(lmin, key);
                lmax = max(lmax, key);
            }
        });
        #pragma unroll
        for (uint32_t delta = 16u; delta; delta >>= 1) {
            lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, delta));
            lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, delta));
        }
        if (lane == 0u && lmin <= lmax) {
            atomicMin(&shared.min_k, lmin);
            atomicMax(&shared.max_k, lmax);
        }
        __syncthreads();

        if (shared.min_k == shared.max_k) {
            if (tid == 0u) shared.threshold = shared.min_k;
            __syncthreads();
        } else {
            find_bin_desc<1024u>(shared, 10u);
            const uint32_t prefix1 = shared.prefix;
            for (uint32_t i = tid; i < 1024u; i += THREADS) shared.bins[i] = 0u;
            __syncthreads();
            candidates.template visit<THREADS>([&](uint32_t bits, uint32_t) {
                const uint32_t key = canonical_key_from_bits(bits);
                if ((key & 0xfffffc00u) == prefix1) {
                    atomicAdd(&shared.bins[key & 1023u], 1u);
                }
            });
            __syncthreads();
            find_bin_desc<1024u>(shared, 0u);
            if (tid == 0u) shared.threshold = shared.prefix;
            __syncthreads();
        }

        const uint32_t threshold = shared.threshold;
        const uint32_t above = args.topk - shared.rank;
        const uint32_t ties = shared.rank;
        const bool det = topk_increase(args);
        const bool need_sort = args.sorted_value || det;

        if constexpr (std::is_same_v<Candidates, RowScores>) {
            // Instant O(K) fast path for uniform/all-equal rows: columns 0..K-1 are already
            // strictly sorted by both (canonical_key DESC, col ASC) and (col ASC).
            if (shared.min_k == shared.max_k && above == 0u && shared.total_ties == candidates.width) {
                for (uint32_t col = tid; col < args.topk; col += THREADS) {
                    write_value_index_dyn(args, row, col, col, candidates.scores[col], out_index_bytes);
                }
                __syncthreads();
                return false;
            }
            // Single-pass forward chunked tie-cut for RowScores: collects >threshold and the
            // first `ties` ==threshold elements in ascending column order with early exit,
            // replacing both 4096-bin column histogram scans + full collect scan.
            if (det && ties < shared.total_ties) {
                const uint32_t* scores = candidates.scores;
                const uint32_t width = candidates.width;
                const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
                uint32_t eq_so_far = 0u;
                for (uint32_t base = 0u; base < width; base += THREADS * 4u) {
                    const uint32_t col0 = base + tid * 4u;
                    uint32_t b[4]{0u, 0u, 0u, 0u};
                    if (aligned && col0 + 3u < width) {
                        const uint4 v = *reinterpret_cast<const uint4*>(scores + col0);
                        b[0] = v.x; b[1] = v.y; b[2] = v.z; b[3] = v.w;
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) if (col0 + j < width) b[j] = scores[col0 + j];
                    }
                    uint32_t eq_mask = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t col = col0 + j;
                        if (col < width) {
                            const uint32_t key = canonical_key_from_bits(b[j]);
                            if (key > threshold) {
                                const uint32_t pos = atomicAdd(&shared.higher, 1u);
                                if (pos < args.topk) {
                                    if (need_sort) {
                                        const uint32_t scol = col | (b[j] == 0x80000000u ? 0x80000000u : 0u);
                                        buf0[pos] = (uint64_t(key) << 32) | scol;
                                    } else {
                                        write_value_index_dyn(args, row, pos, col, b[j], out_index_bytes);
                                    }
                                }
                            } else if (key == threshold && eq_so_far < ties) {
                                eq_mask |= 1u << j;
                            }
                        }
                    }
                    if (eq_so_far < ties && __syncthreads_or(eq_mask != 0u)) {
                        const auto p = topk_select_common::block_prefix(shared.warp_cnt, uint32_t(__popc(eq_mask)));
                        uint32_t cur = eq_so_far + p.exclusive;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            if ((eq_mask >> j) & 1u) {
                                if (cur < ties) {
                                    const uint32_t col = col0 + j;
                                    const uint32_t pos = above + cur;
                                    if (need_sort) {
                                        const uint32_t scol = col | (b[j] == 0x80000000u ? 0x80000000u : 0u);
                                        buf0[pos] = (uint64_t(threshold) << 32) | scol;
                                    } else {
                                        write_value_index_dyn(args, row, pos, col, b[j], out_index_bytes);
                                    }
                                }
                                ++cur;
                            }
                        }
                        eq_so_far += min(p.total, ties - eq_so_far);
                    }
                    __syncthreads();
                    if (eq_so_far >= ties && shared.higher >= above) break;
                }
                __syncthreads();
                return need_sort;
            }
        }

        if (det && ties < shared.total_ties) {
            if (tid == 0u) shared.col_prefix = 0u;
            #pragma unroll 1
            for (uint32_t cpass = 0u; cpass < 2u; ++cpass) {
                for (uint32_t i = tid; i < 4096u; i += THREADS) shared.bins[i] = 0u;
                __syncthreads();
                const uint32_t cp = shared.col_prefix;
                const uint32_t shift = cpass == 0u ? 12u : 0u;
                candidates.template visit<THREADS>([&](uint32_t bits, uint32_t col) {
                    if (canonical_key_from_bits(bits) == threshold &&
                        (cpass == 0u || (col & ~4095u) == cp)) {
                        hist_add_coalesced(shared.bins, (col >> shift) & 4095u);
                    }
                });
                __syncthreads();
                find_bin_asc_4096(shared, shift);
            }
            if (tid == 0u) shared.col_threshold = shared.col_prefix;
            __syncthreads();
        }
        const uint32_t col_cutoff = shared.col_threshold;
        candidates.template visit<THREADS>([&](uint32_t bits, uint32_t col) {
            const uint32_t key = canonical_key_from_bits(bits);
            uint32_t pos = 0xffffffffu;
            if (key > threshold) {
                pos = atomicAdd(&shared.higher, 1u);
            } else if (key == threshold) {
                if (det) {
                    if (col <= col_cutoff) pos = atomicAdd(&shared.higher, 1u);
                } else if (shared.ties < ties) {
                    const uint32_t tp = atomicAdd(&shared.ties, 1u);
                    if (tp < ties) pos = above + tp;
                }
            }
            if (pos < args.topk) {
                if (need_sort) {
                    const uint32_t skey = det ? key : ordered_key_from_bits(bits);
                    const uint32_t scol = det ? (col | (bits == 0x80000000u ? 0x80000000u : 0u)) : col;
                    buf0[pos] = (uint64_t(skey) << 32) | scol;
                } else {
                    write_value_index_dyn(args, row, pos, col, bits, out_index_bytes);
                }
            }
        });
        __syncthreads();
        return need_sort;
    }

    template<typename Candidates>
    __device__ __forceinline__ static void select(const TopkSelectArgs& args, Shared& shared,
                                                  uint32_t row, uint32_t out_index_bytes,
                                                  const Candidates& candidates,
                                                  uint64_t* buf0, uint64_t* buf1) {
        if (collect_only(args, shared, row, out_index_bytes, candidates, buf0)) {
            sort_and_emit(args, shared, row, out_index_bytes, buf0, buf1);
        }
    }
};

// Workspace allocation failed before the normal sampler could scan for NaNs.
// Unsorted rows are independent unless deterministic ordering needs scratch.
__global__ __launch_bounds__(LowVgprRecovery::THREADS) void recover_full_rows(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ LowVgprRecovery::Shared smem;
    auto* scratch = static_cast<uint64_t*>(args.ppu_workspace);
    const bool need_sort = args.sorted_value || topk_increase(args);
    uint64_t* my_buf0 = need_sort ? (scratch + uint64_t(blockIdx.x) * 2u * args.topk) : nullptr;
    uint64_t* my_buf1 = need_sort ? (my_buf0 + args.topk) : nullptr;
    for (uint32_t row = blockIdx.x; row < args.batch_size; row += gridDim.x) {
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        const RowScores input{scores, args.vocab_size};
        bool nan = false;
        input.visit<LowVgprRecovery::THREADS>([&](uint32_t bits, uint32_t) { nan |= is_nan_bits(bits); });
        if (__syncthreads_or(nan)) {
            signal_nan(args, row, out_index_bytes);
            continue;
        }
        LowVgprRecovery::select(args, smem, row, out_index_bytes, input, my_buf0, my_buf1);
    }
}

}  // namespace topk_select_fp32::sampler

namespace topk_select_fp32::small_k {

using sampler::load_tail;

struct Candidate { uint32_t key, bits, index; };
constexpr Candidate INVALID{0, 0xff800000u, INT_MAX};
constexpr uint32_t FULL = 0xffffffffu;

template<bool DET>
__global__ __launch_bounds__(1024) void warp_small_topk(TopkSelectArgs args, uint32_t out_index_bytes) {
    constexpr uint32_t THREADS = 1024, WARPS = THREADS / 32;
    constexpr uint32_t UNROLL = 2, STEP = THREADS * 4, ITEMS = UNROLL * 4;
    __shared__ Candidate partial[WARPS][32];
    __shared__ uint2 block_floor;
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    const uint32_t width = args.vocab_size;
    Candidate local = INVALID;
    uint2 cutoff{0u, 0xffffffffu};
    uint32_t largest = 0u;

    auto process_batch = [&]<bool FULL_BATCH>(uint32_t base, uint2 floor) {
        uint32_t threshold_x = max(cutoff.x, floor.x);
        uint32_t bits[ITEMS];
        uint32_t keys[ITEMS];
        #pragma unroll
        for (uint32_t r = 0; r < UNROLL; ++r) {
            const uint32_t col = base + r * STEP;
            const uint4 word = FULL_BATCH ? *reinterpret_cast<const uint4*>(scores + col)
                                          : load_tail(scores, col, width);
            bits[r * 4 + 0] = word.x;
            bits[r * 4 + 1] = word.y;
            bits[r * 4 + 2] = word.z;
            bits[r * 4 + 3] = word.w;
            if constexpr (FULL_BATCH) {
                keys[r * 4 + 0] = ordered_key_from_bits(word.x);
                keys[r * 4 + 1] = ordered_key_from_bits(word.y);
                keys[r * 4 + 2] = ordered_key_from_bits(word.z);
                keys[r * 4 + 3] = ordered_key_from_bits(word.w);
            } else {
                keys[r * 4 + 0] = col + 0 < width ? ordered_key_from_bits(word.x) : 0u;
                keys[r * 4 + 1] = col + 1 < width ? ordered_key_from_bits(word.y) : 0u;
                keys[r * 4 + 2] = col + 2 < width ? ordered_key_from_bits(word.z) : 0u;
                keys[r * 4 + 3] = col + 3 < width ? ordered_key_from_bits(word.w) : 0u;
            }
        }
        uint32_t hits = 0;
        #pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            largest = max(largest, bits[i] & 0x7fffffffu);
            hits |= uint32_t(keys[i] > threshold_x) << i;
        }
        if (__any_sync(FULL, hits)) {
            if constexpr (DET) {
                // Only needed when threshold_x < 0x80000000u (+0.0f); otherwise every hit > +0.0f != -0.0f.
                if (threshold_x < 0x80000000u) {
                    #pragma unroll
                    for (uint32_t i = 0; i < ITEMS; ++i) {
                        if (keys[i] == 0x7fffffffu) keys[i] = 0x80000000u;
                    }
                }
            }
            while (__any_sync(FULL, hits)) {
                uint32_t best = 0, slot = 0, value = 0;
                // Within a thread, ci(i) = base + (i/4)*STEP + (i&3) is strictly increasing with i,
                // so strict `ki > best` automatically selects the smallest column among equal keys!
                #pragma unroll
                for (uint32_t i = 0; i < ITEMS; ++i) {
                    const uint32_t ki = keys[i];
                    if (((hits >> i) & 1u) && ki > best) {
                        best = ki;
                        slot = i;
                        value = bits[i];
                    }
                }
                uint32_t highest = best;
                #pragma unroll
                for (uint32_t delta = 16; delta; delta >>= 1)
                    highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
                uint32_t origin;
                const uint32_t max_ballot = __ballot_sync(FULL, hits != 0 && best == highest);
                if constexpr (DET) {
                    if (__popc(max_ballot) > 1u) {
                        const uint32_t lo_ballot = __ballot_sync(FULL, hits != 0 && best == highest && slot < 4u);
                        origin = __ffs(lo_ballot ? lo_ballot : max_ballot) - 1;
                    } else {
                        origin = __ffs(max_ballot) - 1;
                    }
                } else {
                    origin = __ffs(max_ballot) - 1;
                }
                const uint32_t incoming_raw = __shfl_sync(FULL, value, origin);
                const uint32_t incoming_slot = __shfl_sync(FULL, slot, origin);
                const uint32_t incoming_col = (base - lane * 4) + origin * 4 +
                                              (incoming_slot / 4) * STEP + (incoming_slot & 3u);
                const uint32_t canon = highest;
                if (lane == origin) hits &= ~(1u << slot);
                const Candidate previous{__shfl_up_sync(FULL, local.key, 1),
                                         __shfl_up_sync(FULL, local.bits, 1),
                                         __shfl_up_sync(FULL, local.index, 1)};
                // Batches advance monotonically and equal keys within a batch are extracted in ascending
                // column order, so any existing entry with local.key == canon strictly precedes incoming_col.
                // Therefore strict `canon > key` is exact for both DET=true and DET=false!
                if (canon > local.key) {
                    if (!lane || !(canon > previous.key))
                        local = {canon, incoming_raw, incoming_col};
                    else
                        local = previous;
                }
                cutoff.x = __shfl_sync(FULL, local.key, args.topk - 1);
                threshold_x = max(cutoff.x, floor.x);
                #pragma unroll
                for (uint32_t i = 0; i < ITEMS; ++i) {
                    if (keys[i] <= threshold_x) hits &= ~(1u << i);
                }
            }
        }
    };

    process_batch.template operator()<true>(threadIdx.x * 4, {0u, 0xffffffffu});
    partial[warp][lane] = local;
    __syncthreads();
    if (warp == 0) {
        uint32_t cursor = 0;
        uint32_t head_key = partial[lane][0].key;
        uint32_t head_idx = uint32_t(partial[lane][0].index);
        uint2 kth{0u, 0xffffffffu};
        for (uint32_t rank = 0; rank < args.topk; ++rank) {
            uint32_t highest = head_key;
            #pragma unroll
            for (uint32_t delta = 16; delta; delta >>= 1)
                highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
            const uint32_t eq_ballot = __ballot_sync(FULL, head_key == highest);
            uint32_t winner;
            if constexpr (DET) {
                if (__popc(eq_ballot) > 1u) {
                    uint32_t win_col = head_key == highest ? head_idx : 0xffffffffu;
                    #pragma unroll
                    for (uint32_t delta = 16; delta; delta >>= 1)
                        win_col = min(win_col, __shfl_xor_sync(FULL, win_col, delta));
                    winner = __ffs(__ballot_sync(FULL, head_key == highest && head_idx == win_col)) - 1;
                    kth = {highest, win_col};
                } else {
                    winner = __ffs(eq_ballot) - 1;
                    kth = {highest, __shfl_sync(FULL, head_idx, winner)};
                }
            } else {
                winner = __ffs(eq_ballot) - 1;
                kth = {highest, 0xffffffffu};
            }
            if (lane == winner) {
                ++cursor;
                if (cursor < args.topk) {
                    head_key = partial[lane][cursor].key;
                    head_idx = uint32_t(partial[lane][cursor].index);
                } else {
                    head_key = 0u;
                    head_idx = 0xffffffffu;
                }
            }
        }
        if (lane == 0) block_floor = kth;
    }
    __syncthreads();
    const uint2 floor = block_floor;

    constexpr uint32_t BATCH = STEP * UNROLL;
    const uint32_t full_end = width / BATCH * BATCH;
    uint32_t batch_start = BATCH;
    for (; batch_start < full_end; batch_start += BATCH)
        process_batch.template operator()<true>(batch_start + threadIdx.x * 4, floor);
    if (batch_start < width)
        process_batch.template operator()<false>(batch_start + threadIdx.x * 4, floor);

    partial[warp][lane] = local;
    if (__syncthreads_or(largest > 0x7f800000u)) {
        sampler::signal_nan(args, row, out_index_bytes);
        return;
    }
    if (warp != 0) return;

    uint32_t cursor = 0;
    Candidate head = partial[lane][0];
    for (uint32_t rank = 0; rank < args.topk; ++rank) {
        uint32_t highest = head.key;
        #pragma unroll
        for (uint32_t delta = 16; delta; delta >>= 1)
            highest = max(highest, __shfl_xor_sync(FULL, highest, delta));
        const uint32_t eq_ballot = __ballot_sync(FULL, head.key == highest);
        uint32_t winner;
        if constexpr (DET) {
            if (__popc(eq_ballot) > 1u) {
                uint32_t win_col = head.key == highest ? uint32_t(head.index) : 0xffffffffu;
                #pragma unroll
                for (uint32_t delta = 16; delta; delta >>= 1)
                    win_col = min(win_col, __shfl_xor_sync(FULL, win_col, delta));
                winner = __ffs(__ballot_sync(FULL, head.key == highest && uint32_t(head.index) == win_col)) - 1;
            } else {
                winner = __ffs(eq_ballot) - 1;
            }
        } else {
            winner = __ffs(eq_ballot) - 1;
        }
        const uint32_t bits = __shfl_sync(FULL, head.bits, winner);
        const uint32_t index = __shfl_sync(FULL, head.index, winner);
        if (lane == 0) sampler::write_value_index_dyn(args, row, rank, index, bits, out_index_bytes);
        if (lane == winner) {
            ++cursor;
            head = cursor < args.topk ? partial[lane][cursor] : INVALID;
        }
    }
}

}  // namespace topk_select_fp32::small_k


namespace topk_select_fp32::bucket {

constexpr uint32_t BINS = 16;
// Keep moderate k1024 overflow for local sorting instead of retrying the row.
constexpr uint32_t MIN_CAPACITY = 2048;
constexpr uint32_t RETAINED_MULTIPLIER = 2;
constexpr uint32_t THREADS = 256;
constexpr uint32_t SMALL_K_SCAN_ITEMS = 16;
constexpr uint32_t LARGE_K_SCAN_ITEMS = 8;
constexpr uint32_t MASK_BITS_PER_WORD = 32;
struct Header {
    uint32_t floor[BINS];
    uint32_t count[BINS + 1];
    uint32_t nan, retry, above_top;
};

using sampler::FlaggedCandidates;
using sampler::LowVgprRecovery;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::census_key;
using sampler::is_nan_bits;
using sampler::sampler_column;
using sampler::signal_nan;
using sampler::write_value_index_dyn;
using sampler::write_value_index_ptr;

constexpr uint32_t ITEMS = LARGE_K_SCAN_ITEMS;
constexpr uint32_t TILE = THREADS * ITEMS;
constexpr uint32_t FINISH_SORT_CAPACITY = 2048;

__device__ size_t row_words(const TopkSelectArgs& args) {
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    return sizeof(Header) / sizeof(uint32_t) + (BINS + 1) * capacity;
}

__device__ Header* row_state(const TopkSelectArgs& args, uint32_t row) {
    return reinterpret_cast<Header*>(static_cast<uint32_t*>(args.ppu_workspace) + row * row_words(args));
}

template<uint32_t ScanItems>
using TopMask = std::conditional_t<ScanItems == SMALL_K_SCAN_ITEMS, uint16_t, uint8_t>;

template<uint32_t ScanItems>
__device__ TopMask<ScanItems>* top_bucket_masks(const TopkSelectArgs& args, uint32_t row, uint32_t stride) {
    auto* base = static_cast<uint32_t*>(args.ppu_workspace) + args.batch_size * row_words(args);
    return reinterpret_cast<TopMask<ScanItems>*>(base) + uint64_t(row) * stride;
}

using SampleSort = sail::cub::BlockRadixSort<uint32_t, THREADS, ITEMS>;
struct SampleStorage {
    SampleSort::TempStorage temp;
    uint32_t ordered[TILE];
};

// Sampled ranks control the load per CTA. Only the full-row counts can
// certify that the buckets contain all winners.
static __global__ __launch_bounds__(THREADS) void sample_bounds(TopkSelectArgs args, uint32_t small_k) {
    const unsigned rank_numerator = small_k ? 5u : 3u;
    constexpr unsigned sample_low_bit = 16;
    __shared__ SampleStorage storage;
    auto& ordered = storage.ordered;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t keys[ITEMS];
    for (unsigned j = 0; j < ITEMS; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        keys[j] = census_key(input[sampler_column<TILE>(i, args.vocab_size, blockIdx.x)]);
    }
    SampleSort(storage.temp).SortDescendingBlockedToStriped(keys, sample_low_bit, 32);
    for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
    __syncthreads();
    auto rank_for_weight = [&](uint32_t weight) {
        return (uint64_t(weight) * args.topk * TILE - 1) / (2 * BINS * args.vocab_size);
    };
    uint32_t lower_margin = 0;
    if (!small_k) {
        lower_margin = 6;
        if (args.topk > FINISH_SORT_CAPACITY) {
            const unsigned base = rank_for_weight(BINS * rank_numerator);
            const unsigned wider = rank_for_weight(BINS * rank_numerator + BINS / 2);
            const unsigned witness = min(TILE - 1, wider + (wider - base));
            // Only widen if the sampled tail moves down and continues past
            // the proposed floor. A flat digit across the extra rank span
            // cannot estimate the population of a wider finish bucket.
            const uint32_t floor_digit = ordered[wider] >> sample_low_bit;
            lower_margin = (ordered[base] >> sample_low_bit) > floor_digit &&
                           floor_digit > (ordered[witness] >> sample_low_bit);
        }
    }
    auto sampled_rank = [&](uint32_t bins) {
        return rank_for_weight(bins * rank_numerator + lower_margin * (max(bins, BINS / 2) - BINS / 2));
    };
    // A coarse sort cannot separate any of the target ranks when they all
    // lie in the same digit. Resolve their full keys before picking floors.
    const uint32_t first_key = ordered[sampled_rank(1)];
    const uint32_t digit = first_key >> sample_low_bit;
    const bool same_digit = digit == (ordered[sampled_rank(BINS)] >> sample_low_bit);
    const uint32_t digit_base = digit << sample_low_bit;
    bool refine = false;
    if (same_digit) {
        bool distinct = false;
        #pragma unroll
        for (unsigned j = 0; j < ITEMS; ++j)
            distinct |= (keys[j] >> sample_low_bit) == digit && keys[j] != first_key;
        refine = __syncthreads_or(distinct);
        if (refine) {
            // Preserve the rank of items outside this digit with sentinels.
            // The selected ranks only need the 16 within-digit bits.
            constexpr uint32_t digit_size = 1u << sample_low_bit;
            #pragma unroll
            for (unsigned j = 0; j < ITEMS; ++j)
                keys[j] = keys[j] < digit_base ? 0 : min(keys[j] - digit_base, digit_size) + 1;
            SampleSort(storage.temp).SortDescendingBlockedToStriped(keys, 0, sample_low_bit + 1);
            for (unsigned j = 0; j < ITEMS; ++j) ordered[threadIdx.x + j * THREADS] = keys[j];
            __syncthreads();
        }
    }
    Header* state = row_state(args, blockIdx.x);
    if (threadIdx.x < BINS) {
        unsigned rank = sampled_rank(threadIdx.x + 1);
        // Represent a sampled digit by its first key. Cutoffs stay
        // monotone, and a uniform digit retains its original value.
        if (!same_digit) {
            const uint32_t digit = ordered[rank] >> sample_low_bit;
            unsigned first = 0;
            while (first < rank) {
                const unsigned mid = first + (rank - first) / 2;
                if ((ordered[mid] >> sample_low_bit) > digit) first = mid + 1;
                else rank = mid;
            }
            rank = first;
        }
        const uint32_t key = ordered[rank];
        state->floor[threadIdx.x] = refine ? digit_base + key - 1 : key;
    }
    if (threadIdx.x <= BINS) state->count[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        state->nan = 0;
        state->retry = 0;
        state->above_top = 0;
    }
}

template<unsigned ScanItems>
static __global__ __launch_bounds__(THREADS) void partition_tiles(TopkSelectArgs args) {
    __shared__ uint32_t floors[BINS], counts[BINS + 1], bases[BINS + 1];
    Header* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(blockIdx.y) * args.stride_input_batch;
    auto* columns = reinterpret_cast<uint32_t*>(state + 1);
    if (threadIdx.x < BINS) floors[threadIdx.x] = state->floor[threadIdx.x];
    if (threadIdx.x <= BINS) counts[threadIdx.x] = 0;
    __syncthreads();

    uint32_t bins[ScanItems], positions[ScanItems];
    bool nan = false, above_top = false;
    uint32_t tile = blockIdx.x * THREADS * ScanItems;
    const unsigned capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = BINS + 1;
        uint32_t col = tile + j * THREADS + threadIdx.x;
        if (col < args.vocab_size) {
            uint32_t bits = input[col], key = canonical_key_from_bits(bits);
            nan |= is_nan_bits(bits);
            above_top |= key > floors[0];
            if (key >= floors[BINS - 1]) {
                // Equal-to-cutoff keys have their own bin. Repeated interior
                // floors assign a key to the first matching descending range.
                bin = BINS;
                if (key > floors[BINS - 1]) {
                    bin = 0;
                    #pragma unroll
                    for (int step = BINS / 2; step; step /= 2) {
                        if (key < floors[bin + step - 1]) bin += step;
                    }
                }
                positions[j] = atomicAdd(&counts[bin], 1u);
            }
        }
        bins[j] = bin;
    }
    if (__syncthreads_or(nan) && threadIdx.x == 0) atomicExch(&state->nan, 1u);
    if (__syncthreads_or(above_top) && threadIdx.x == 0) atomicExch(&state->above_top, 1u);
    if (threadIdx.x <= BINS) {
        uint32_t count = counts[threadIdx.x];
        bases[threadIdx.x] = count ? atomicAdd(&state->count[threadIdx.x], count) : 0;
    }
    __syncthreads();
    uint32_t top_hits = 0;
    #pragma unroll
    for (unsigned j = 0; j < ScanItems; ++j) {
        unsigned bin = bins[j];
        top_hits |= uint32_t(bin == 0) << j;
        if (bin <= BINS) {
            unsigned dest = bases[bin] + positions[j];
            if (dest < capacity) columns[bin * capacity + dest] = tile + j * THREADS + threadIdx.x;
        }
    }
    static_assert(sizeof(TopMask<ScanItems>) * 8 == ScanItems);
    top_bucket_masks<ScanItems>(args, blockIdx.y, gridDim.x * THREADS)[blockIdx.x * THREADS + threadIdx.x] =
        static_cast<TopMask<ScanItems>>(top_hits);
}

template<unsigned Capacity>
using BucketSort = sail::cub::BlockRadixSort<uint32_t, THREADS, Capacity / THREADS, uint32_t>;

template<unsigned Capacity>
struct BucketTieScratch {
    uint32_t keys[Capacity];
    uint32_t cols[Capacity];
};

template<unsigned Capacity, bool DET>
__device__ void sort_bucket(const uint32_t* input, const uint32_t* columns, uint32_t count, uint32_t emit,
                            uint32_t* values, void* indices, int64_t offset, uint32_t out_index_bytes,
                            typename BucketSort<Capacity>::TempStorage& temp,
                            BucketTieScratch<Capacity>& tie, uint32_t* sm_mm,
                            bool uniform_keys) {
    constexpr unsigned items = Capacity / THREADS;
    uint32_t keys[items], cols[items];
    if constexpr (!DET) {
        constexpr uint32_t WARPS = THREADS / 32u;
        const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        uint32_t lo = 0xffffffffu, hi = 0u;
        #pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            unsigned i = threadIdx.x + j * THREADS;
            if (i < count) {
                const uint32_t col = columns[i];
                const uint32_t key = canonical_key_from_bits(input[col]);
                cols[j] = col;
                keys[j] = key;
                lo = min(lo, key);
                hi = max(hi, key);
            } else {
                cols[j] = 0u;
                keys[j] = 0u;
            }
        }
        lo = __reduce_min_sync(0xffffffffu, lo);
        hi = __reduce_max_sync(0xffffffffu, hi);
        if (lane == 0u) { sm_mm[warp] = lo; sm_mm[WARPS + warp] = hi; }
        __syncthreads();
        lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_mm[lane] : 0xffffffffu);
        hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_mm[WARPS + lane] : 0u);
        const uint32_t span = hi - lo;
        const bool use_offset = span < 0xffffffffu;
        const uint32_t end_bit = span == 0u ? 0u : (use_offset ? (32u - __clz(span + 1u)) : 32u);
        if (span > 0u) {
            #pragma unroll
            for (unsigned j = 0; j < items; ++j) {
                const unsigned i = threadIdx.x + j * THREADS;
                keys[j] = (i < count) ? (use_offset ? (keys[j] - lo + 1u) : keys[j]) : 0u;
            }
            BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols, 0, end_bit);
        }
        #pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            unsigned i = threadIdx.x + j * THREADS;
            if (i < emit) {
                if (span == 0u) {
                    write_value_index_ptr(indices, values, i, cols[j], input[cols[j]], offset, out_index_bytes);
                } else {
                    const uint32_t ordered = use_offset ? (keys[j] - 1u + lo) : keys[j];
                    const uint32_t bits = (ordered == 0x80000000u)
                        ? input[cols[j]]
                        : (ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
                    write_value_index_ptr(indices, values, i, cols[j], bits, offset, out_index_bytes);
                }
            }
        }
        return;
    } else if (uniform_keys) {
        #pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            unsigned i = threadIdx.x + j * THREADS;
            const uint32_t col = i < count ? columns[i] : uint32_t(INT_MAX);
            cols[j] = col;
            keys[j] = i < count ? (0x7ffffu - col) : 0u;
        }
        BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols, 0, 19);
    } else {
        // Fast coalesced SortDescendingBlockedToStriped + in-warp pair-tie register fixup
        // (resolves isolated length-2 ties in registers with 0 SMEM spill; falls back to SMEM
        // insertion sort for cross-warp ties or runs >= 3).
        constexpr uint32_t WARPS = THREADS / 32u;
        const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        uint32_t lo = 0xffffffffu, hi = 0u;
        #pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            unsigned i = threadIdx.x + j * THREADS;
            if (i < count) {
                const uint32_t col = columns[i];
                const uint32_t key = canonical_key_from_bits(input[col]);
                cols[j] = col;
                keys[j] = key;
                lo = min(lo, key);
                hi = max(hi, key);
            } else {
                cols[j] = uint32_t(INT_MAX);
                keys[j] = 0u;
            }
        }
        lo = __reduce_min_sync(0xffffffffu, lo);
        hi = __reduce_max_sync(0xffffffffu, hi);
        if (lane == 0u) { sm_mm[warp] = lo; sm_mm[WARPS + warp] = hi; }
        __syncthreads();
        lo = __reduce_min_sync(0xffffffffu, lane < WARPS ? sm_mm[lane] : 0xffffffffu);
        hi = __reduce_max_sync(0xffffffffu, lane < WARPS ? sm_mm[WARPS + lane] : 0u);
        const uint32_t span = hi - lo;
        const bool use_offset = span < 0xffffffffu;
        const uint32_t end_bit = span == 0u ? 0u : (use_offset ? (32u - __clz(span + 1u)) : 32u);
        if (span > 0u) {
            #pragma unroll
            for (unsigned j = 0; j < items; ++j) {
                const unsigned i = threadIdx.x + j * THREADS;
                keys[j] = (i < count) ? (use_offset ? (keys[j] - lo + 1u) : keys[j]) : 0u;
            }
            BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols, 0, end_bit);
            if (!sampler::detect_smem_tie_needed<THREADS, items>(keys, count, sm_mm + 2u * WARPS)) {
                #pragma unroll
                for (unsigned j = 0; j < items; ++j) {
                    const unsigned i = threadIdx.x + j * THREADS;
                    const uint32_t col = sampler::resolve_inwarp_pair_tie(keys[j], cols[j], i, count);
                    if (i < emit) {
                        const uint32_t ordered = use_offset ? (keys[j] - 1u + lo) : keys[j];
                        const uint32_t bits = (ordered == 0x80000000u)
                            ? input[col]
                            : (ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
                        write_value_index_ptr(indices, values, i, col, bits, offset, out_index_bytes);
                    }
                }
                return;
            }
            #pragma unroll
            for (unsigned j = 0; j < items; ++j) {
                const unsigned i = threadIdx.x + j * THREADS;
                tie.keys[i] = keys[j];
                tie.cols[i] = cols[j];
            }
            __syncthreads();
            const bool long_run = sampler::sort_short_tie_runs_smem<THREADS, items>(tie.keys, tie.cols, count, emit);
            if (!__syncthreads_or(long_run)) {
                #pragma unroll
                for (unsigned j = 0; j < items; ++j) {
                    const unsigned i = threadIdx.x + j * THREADS;
                    if (i < emit) {
                        const uint32_t col = tie.cols[i];
                        const uint32_t ordered = use_offset ? (tie.keys[i] - 1u + lo) : tie.keys[i];
                        const uint32_t bits = (ordered == 0x80000000u)
                            ? input[col]
                            : (ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
                        write_value_index_ptr(indices, values, i, col, bits, offset, out_index_bytes);
                    }
                }
                return;
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            unsigned i = threadIdx.x + j * THREADS;
            const uint32_t col = i < count ? columns[i] : uint32_t(INT_MAX);
            cols[j] = col;
            keys[j] = i < count ? (0x7ffffu - col) : 0u;
        }
        if (span == 0u) {
            BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols, 0, 19);
        } else {
            BucketSort<Capacity>(temp).SortDescending(keys, cols, 0, 19);
            __syncthreads();
            #pragma unroll
            for (unsigned j = 0; j < items; ++j) {
                const uint32_t k = cols[j] != uint32_t(INT_MAX) ? canonical_key_from_bits(input[cols[j]]) : 0u;
                keys[j] = (cols[j] != uint32_t(INT_MAX)) ? (use_offset ? (k - lo + 1u) : k) : 0u;
            }
            BucketSort<Capacity>(temp).SortDescendingBlockedToStriped(keys, cols, 0, end_bit);
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        unsigned i = threadIdx.x + j * THREADS;
        if (i < emit) {
            write_value_index_ptr(indices, values, i, cols[j], input[cols[j]], offset, out_index_bytes);
        }
    }
}

template<bool SmallK, bool DET>
__global__ __launch_bounds__(THREADS) void finish_buckets(TopkSelectArgs args, uint32_t out_index_bytes) {
    unsigned row = blockIdx.y, bin = blockIdx.x;
    Header* state = row_state(args, row);
    if (state->nan) return;
    unsigned count = state->count[bin], start = 0;
    for (unsigned q = 0; q < bin; ++q) start += state->count[q];
    if (bin == BINS && start + count < args.topk && threadIdx.x == 0) atomicOr(&state->retry, 1u);
    if (start >= args.topk || count == 0) return;

    unsigned capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    const auto* columns = reinterpret_cast<const uint32_t*>(state + 1) + bin * capacity;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch + start;
    void* indices = static_cast<uint8_t*>(args.output_index) +
        (uint64_t(row) * args.stride_output_index_batch + start) * out_index_bytes;
    int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    __shared__ alignas(16) union {
        BucketSort<256>::TempStorage tiny;
        BucketSort<1024>::TempStorage small;
        BucketSort<2048>::TempStorage large;
        BucketTieScratch<256> tie_tiny;
        BucketTieScratch<1024> tie_small;
        BucketTieScratch<2048> tie_large;
    } temp;
    static_assert(alignof(decltype(temp)) >= 16);
    __shared__ uint32_t sm_mm[THREADS / 32u * 2u + (DET ? (FINISH_SORT_CAPACITY / 32u) : 0u)];
    unsigned emit = min(count, args.topk - start);
    bool uniform = bin == BINS || (bin == 0 && !state->above_top);
    // Counts cover the full bin; the workspace has a bounded overflow reserve.
    // Uniform bins exceeding FINISH_SORT_CAPACITY/capacity run inline 4K-elem/chunk 1-barrier scan
    // in parallel with other bins (0 retry_rows serialization!).
    if constexpr (DET) {
        if (bin == 0 && !state->above_top && count == args.vocab_size) {
            for (unsigned i = threadIdx.x; i < emit; i += THREADS) {
                write_value_index_ptr(indices, values, i, i, input[i], offset, out_index_bytes);
            }
            return;
        }
        const bool need_bin_order = args.sorted_value || emit < count;
        if (uniform && (count > capacity || (need_bin_order && count > FINISH_SORT_CAPACITY))) {
            if (bin == BINS && start + count < args.topk) return;
            const uint32_t bin_key = (bin == BINS) ? state->floor[BINS - 1] : state->floor[0];
            if (count <= capacity && args.vocab_size <= 131072u) {
                // Zero-SMEM 16 KiB bitmap sort in `temp` (0 HBM input scan).
                static_assert(sizeof(temp) >= 4096u * sizeof(uint32_t));
                const uint32_t raw_pivot = (bin_key >= 0x80000000u) ? (bin_key ^ 0x80000000u) : ~bin_key;
                const bool is_zero = raw_pivot == 0u;
                bm_sort_dynamic_emit<THREADS, 4u>(
                    reinterpret_cast<uint32_t*>(&temp), sm_mm, args.vocab_size,
                    [&](uint32_t* bm) {
                        for (uint32_t i = threadIdx.x; i < count; i += THREADS) {
                            const uint32_t c = columns[i];
                            atomicOr(&bm[c >> 5], 1u << (c & 31u));
                        }
                    },
                    [&](uint32_t pos, uint32_t col) {
                        if (pos < emit)
                            write_value_index_ptr(indices, values, pos, col,
                                                  is_zero ? input[col] : raw_pivot, offset, out_index_bytes);
                    });
                return;
            }
            sampler::scan_emit_equal_4stripe<THREADS>(
                input, args.vocab_size, bin_key, emit, sm_mm,
                [&](uint32_t pos, uint32_t col, uint32_t raw) {
                    write_value_index_ptr(indices, values, pos, col, raw, offset, out_index_bytes);
                });
            return;
        }
        if (count > capacity) {
            if (threadIdx.x == 0) atomicOr(&state->retry, 1u);
            return;
        }
        if (!need_bin_order) {
            // For !sorted_value && K <= 4096 && vocab <= 262144, retry_rows_and_sort_bm8k always
            // re-gathers values from input[col] after sorting indices; skip redundant input[col] gather & value store!
            const bool defer_vals = !args.sorted_value && args.topk <= 4096u && args.vocab_size <= 262144u;
            if (defer_vals) {
                if (out_index_bytes == 8u) {
                    auto* idx64 = static_cast<int64_t*>(indices);
                    for (unsigned i = threadIdx.x; i < emit; i += THREADS) idx64[i] = int64_t(columns[i]) + offset;
                } else {
                    auto* idx32 = static_cast<int32_t*>(indices);
                    for (unsigned i = threadIdx.x; i < emit; i += THREADS) idx32[i] = int32_t(int64_t(columns[i]) + offset);
                }
            } else {
                for (unsigned i = threadIdx.x; i < emit; i += THREADS) {
                    uint32_t col = columns[i];
                    write_value_index_ptr(indices, values, i, col, input[col], offset, out_index_bytes);
                }
            }
            return;
        }
        if (count > FINISH_SORT_CAPACITY) {
            if (threadIdx.x == 0) atomicOr(&state->retry, 1u);
            return;
        }
    } else {
        if (bin == 0 && !state->above_top && count == args.vocab_size) {
            for (unsigned i = threadIdx.x; i < emit; i += THREADS) {
                write_value_index_ptr(indices, values, i, i, input[i], offset, out_index_bytes);
            }
            return;
        }
        if (!uniform && count > capacity) {
            if (threadIdx.x == 0) atomicOr(&state->retry, 1u);
            return;
        }
        if (!args.sorted_value && emit == count) uniform = true;
        if (!uniform && count > FINISH_SORT_CAPACITY) {
            bool mixed = false;
            uint32_t first = canonical_key_from_bits(input[columns[0]]);
            for (unsigned i = threadIdx.x; i < count; i += THREADS)
                mixed |= canonical_key_from_bits(input[columns[i]]) != first;
            if (__syncthreads_or(mixed)) {
                if (threadIdx.x == 0) atomicOr(&state->retry, 1u);
                return;
            }
            uniform = true;
        }
        if (uniform) {
            for (unsigned i = threadIdx.x; i < emit; i += THREADS) {
                uint32_t col = columns[i];
                write_value_index_ptr(indices, values, i, col, input[col], offset, out_index_bytes);
            }
            return;
        }
    }
    if (count <= 256) {
        sort_bucket<256, DET>(input, columns, count, emit, values, indices, offset, out_index_bytes,
                              temp.tiny, temp.tie_tiny, sm_mm, uniform);
        return;
    }
    if (count <= 1024)
        sort_bucket<1024, DET>(input, columns, count, emit, values, indices, offset, out_index_bytes,
                               temp.small, temp.tie_small, sm_mm, uniform);
    else
        sort_bucket<2048, DET>(input, columns, count, emit, values, indices, offset, out_index_bytes,
                               temp.large, temp.tie_large, sm_mm, uniform);
}

template<bool SmallK>
constexpr unsigned RETRY_THREADS = 512;

struct ColumnPairs {
    const uint32_t* scores;
    const uint32_t* columns;

    __device__ uint64_t operator[](uint32_t position) const {
        const uint32_t col = columns[position];
        return (uint64_t(scores[col]) << 32) | col;
    }
};

template<typename Kernel>
__device__ __forceinline__ bool recover_from_buckets(TopkSelectArgs args, typename Kernel::Shared& smem,
                                                     Header* state, uint32_t row, uint32_t out_index_bytes,
                                                     uint32_t& sort_start, uint32_t& sort_k, uint32_t& sort_scratch_bin) {
    const bool det = topk_increase(args);
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    uint32_t prefix = 0, pending = 0;
    for (uint32_t bin = 0; bin <= BINS && prefix < args.topk; ++bin) {
        const uint32_t count = state->count[bin];
        if (count == 0) continue;
        const bool uniform = bin == BINS || (bin == 0 && !state->above_top);
        if (!uniform && count > capacity) return false;
        const bool skipped = det
            ? (!uniform && (args.sorted_value || prefix + count > args.topk) && count > FINISH_SORT_CAPACITY)
            : (!uniform && count > FINISH_SORT_CAPACITY);
        if (skipped) pending |= 1u << bin;
        prefix += count;
    }
    if (prefix < args.topk) return false;
    if ((args.sorted_value || topk_increase(args)) && __popc(pending) > 1)
        return false;

    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* columns = reinterpret_cast<uint32_t*>(state + 1);
    while (pending) {
        const uint32_t bin = __ffs(pending) - 1;
        pending &= pending - 1;
        uint32_t start = 0;
        for (uint32_t q = 0; q < bin; ++q) start += state->count[q];
        const uint32_t count = state->count[bin];
        auto slice = args;
        slice.topk = min(args.topk - start, count);
        slice.output_index = static_cast<uint8_t*>(args.output_index) + uint64_t(start) * out_index_bytes;
        slice.output_value = static_cast<uint32_t*>(args.output_value) + start;
        const uint32_t scratch_bin = bin >= 2u ? 0u : 2u;
        auto* scratch = reinterpret_cast<uint64_t*>(columns + scratch_bin * capacity);
        if (Kernel::collect_only(slice, smem, row, out_index_bytes,
                                 SavedCandidates{ColumnPairs{scores, columns + bin * capacity}, count},
                                 scratch)) {
            sort_start = start;
            sort_k = slice.topk;
            sort_scratch_bin = scratch_bin;
        }
        __syncthreads();
    }
    return true;
}

template<bool SmallK>
__device__ __forceinline__ void emit_uniform_overflow_bins(
    const TopkSelectArgs& args, Header* state, uint32_t row, uint32_t out_index_bytes, uint32_t* ws) {
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    uint32_t start = 0u;
    for (uint32_t bin = 0u; bin <= BINS && start < args.topk; ++bin) {
        const uint32_t count = state->count[bin];
        if (count > 0u) {
            const bool uniform = bin == BINS || (bin == 0u && !state->above_top);
            const uint32_t emit = min(count, args.topk - start);
            const bool need_bin_order = args.sorted_value || emit < count;
            if (uniform && !(bin == 0u && !state->above_top && count == args.vocab_size) &&
                (count > capacity || (need_bin_order && count > FINISH_SORT_CAPACITY))) {
                const uint32_t bin_key = (bin == BINS) ? state->floor[BINS - 1] : state->floor[0];
                auto* values = static_cast<uint32_t*>(args.output_value) +
                               uint64_t(row) * args.stride_output_value_batch + start;
                void* indices = static_cast<uint8_t*>(args.output_index) +
                                (uint64_t(row) * args.stride_output_index_batch + start) * out_index_bytes;
                sampler::scan_emit_equal_4stripe<RETRY_THREADS<SmallK>>(
                    scores, args.vocab_size, bin_key, emit, ws,
                    [&](uint32_t pos, uint32_t col, uint32_t raw) {
                        write_value_index_ptr(indices, values, pos, col, raw, offset, out_index_bytes);
                    });
                __syncthreads();
            }
            start += count;
        }
    }
}

template<bool SmallK>
__device__ __forceinline__ void retry_row_body(
    const TopkSelectArgs& args, Header* state, uint32_t row, uint32_t out_index_bytes,
    LowVgprRecovery::Shared& smem) {
    using Kernel = LowVgprRecovery;
    if ((state->retry & 1u) == 0u) {
        emit_uniform_overflow_bins<SmallK>(args, state, row, out_index_bytes, smem.bins);
        return;
    }
    auto* columns = reinterpret_cast<uint32_t*>(state + 1);
    const uint32_t capacity = RETAINED_MULTIPLIER * max(args.topk, MIN_CAPACITY);
    uint32_t sort_start = 0u, sort_k = 0u, sort_scratch_bin = 0u;
    bool did_partial_bins = false;
    if (state->count[0] > capacity && state->count[0] <= args.vocab_size / 4) {
        constexpr uint32_t items = SmallK ? SMALL_K_SCAN_ITEMS : LARGE_K_SCAN_ITEMS;
        constexpr uint32_t tile = THREADS * items;
        const uint32_t words = ((args.vocab_size + tile - 1) / tile) * THREADS;
        const auto* masks = top_bucket_masks<items>(args, row, words);
        auto column = [](uint32_t word, uint32_t bit) {
            return (word / THREADS) * tile + bit * THREADS + word % THREADS;
        };
        const auto* scores = static_cast<const uint32_t*>(args.input) +
                             uint64_t(row) * args.stride_input_batch;
        if (Kernel::collect_only(args, smem, row, out_index_bytes,
                                 FlaggedCandidates{scores, masks, words, column},
                                 reinterpret_cast<uint64_t*>(columns))) {
            sort_k = args.topk;
        }
    } else if (recover_from_buckets<Kernel>(args, smem, state, row, out_index_bytes,
                                            sort_start, sort_k, sort_scratch_bin)) {
        did_partial_bins = true;
    } else {
        const auto* scores = static_cast<const uint32_t*>(args.input) +
                             uint64_t(row) * args.stride_input_batch;
        if (Kernel::collect_only(args, smem, row, out_index_bytes,
                                 RowScores{scores, args.vocab_size},
                                 reinterpret_cast<uint64_t*>(columns))) {
            sort_k = args.topk;
        }
    }
    if (sort_k > 0u) {
        auto sub = args;
        sub.topk = sort_k;
        sub.output_index = static_cast<uint8_t*>(args.output_index) + uint64_t(sort_start) * out_index_bytes;
        sub.output_value = static_cast<uint32_t*>(args.output_value) + sort_start;
        auto* sbase = reinterpret_cast<uint64_t*>(columns + sort_scratch_bin * capacity);
        Kernel::sort_and_emit(sub, smem, row, out_index_bytes, sbase, sbase + sort_k);
    }
    if (did_partial_bins && (state->retry & 2u)) {
        __syncthreads();
        emit_uniform_overflow_bins<SmallK>(args, state, row, out_index_bytes, smem.bins);
    }
}

template<bool SmallK>
__global__ PPU_FP32_LAUNCH_BOUNDS(RETRY_THREADS<SmallK>, 2) void retry_rows(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    __shared__ LowVgprRecovery::Shared smem;
    Header* state = row_state(args, blockIdx.x);
    if (state->nan) signal_nan(args, blockIdx.x, out_index_bytes);
    else if (state->retry) retry_row_body<SmallK>(args, state, blockIdx.x, out_index_bytes, smem);
}
using R10_8_6_4K_Scratch = topk_select_fp32::R10_8_6_Scratch<512u, 4096u>;

template<uint32_t MAX_K>
__device__ __forceinline__ void sort_outputs_by_index_r10_8(
    const TopkSelectArgs& args, Header* state, uint32_t row, uint32_t out_index_bytes, R10_8_6_4K_Scratch& sc) {
    constexpr uint32_t S_THREADS = 512u;
    constexpr uint32_t IPT = MAX_K / S_THREADS;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t count = args.topk;
    if (count == 0u) return;
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    auto* idx32 = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    auto* idx64 = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    // When vocab_size <= 2^18 (262,144) and count <= 4096, pack (col << 12) | orig_pos into 30 bits
    // and stage contiguous output_value in workspace (L2 hit) to avoid 4096 random HBM gathers from input.
    const bool use_l2_vals = args.vocab_size <= (1u << 18);
    uint32_t* saved_vals = reinterpret_cast<uint32_t*>(state + 1);
    if (use_l2_vals) {
        for (uint32_t i = t; i < count; i += S_THREADS) saved_vals[i] = values[i];
    }

    sc.h0[t] = 0u;
    sc.h0[t + 512u] = 0u;
    __syncthreads();
    uint32_t vals[IPT], ds[IPT], loc[IPT];
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t i = (warp * IPT + j) * 32u + lane;
        uint32_t col = 0u;
        if (i < count) {
            const int64_t out_idx = out_index_bytes == 8u ? idx64[i] : int64_t(idx32[i]);
            col = uint32_t(out_idx - offset);
        }
        vals[j] = use_l2_vals ? ((col << 12) | i) : col;
        const uint32_t d = col & 1023u;
        ds[j] = d;
        loc[j] = i < count ? atomicAdd(&sc.h0[d], 1u) : 0u;
    }
    __syncthreads();
    topk_select_fp32::r10_prefix_1024<S_THREADS>(sc.h0, sc.wsum);
    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t i = (warp * IPT + j) * 32u + lane;
        if (i < count) sc.buf0[sc.h0[ds[j]] + loc[j]] = vals[j];
    }
    static_assert(sizeof(sc.wh) % sizeof(uint32_t) == 0u);
    constexpr uint32_t WH_U32 = uint32_t(sizeof(sc.wh)) >> 2;
    for (uint32_t i = t; i < WH_U32; i += S_THREADS) reinterpret_cast<uint32_t*>(sc.wh)[i] = 0u;
    __syncthreads();

    #pragma unroll
    for (uint32_t j = 0u; j < IPT; ++j) {
        const uint32_t i = (warp * IPT + j) * 32u + lane;
        vals[j] = i < count ? sc.buf0[i] : 0u;
    }
    topk_select_fp32::r10_warp_match_pass<S_THREADS, MAX_K, 256u, uint16_t>(
        vals, count, use_l2_vals ? 22u : 10u, sc.wh, reinterpret_cast<uint16_t*>(sc.buf0), sc.wsum, sc.out_s);
    const uint32_t* final_buf = sc.out_s;

    if (!use_l2_vals) {
        #pragma unroll
        for (uint32_t j = 0u; j < IPT; ++j) {
            const uint32_t i = (warp * IPT + j) * 32u + lane;
            vals[j] = i < count ? sc.out_s[i] : 0u;
        }
        reinterpret_cast<uint32_t*>(sc.wh2)[t] = 0u;
        __syncthreads();
        topk_select_fp32::r10_warp_match_pass<S_THREADS, MAX_K, 64u, uint16_t>(
            vals, count, 18u, sc.wh2, reinterpret_cast<uint16_t*>(sc.out_s), sc.wsum, sc.buf0);
        final_buf = sc.buf0;
    }

    for (uint32_t i = t; i < count; i += S_THREADS) {
        const uint32_t entry = final_buf[i];
        const uint32_t col = use_l2_vals ? (entry >> 12) : entry;
        if (out_index_bytes == 8u) idx64[i] = int64_t(col) + offset;
        else idx32[i] = int32_t(int64_t(col) + offset);
        values[i] = use_l2_vals ? saved_vals[entry & 4095u] : input[col];
    }
}

struct alignas(16) Bm8kCoalescedScratch {
    // `bm` and `out_s` are strictly separated by the `__syncthreads()` inside `bm_sort_dynamic_emit`:
    // for vocab_size <= 262144, THREADS == 512, MAX_U4PT == 4, every thread finishes loading `bm` into
    // `bm_reg[4]` before the `wsum` barrier and never reads `bm` again, while `emit()` writes `out_s`
    // only after that barrier. Keep `wsum` disjoint from `out_s` so warps reading `wsum[lane]` after
    // the barrier cannot race with warps writing `out_s`.
    union {
        alignas(16) uint32_t bm[8192u];
        alignas(16) uint32_t out_s[4096u];
    };
    alignas(16) uint32_t wsum[16u];
};
static_assert(sizeof(Bm8kCoalescedScratch) <= 49152u);

__device__ __forceinline__ void sort_outputs_by_index_bm8k_coalesced(
    const TopkSelectArgs& args, uint32_t row, uint32_t out_index_bytes, Bm8kCoalescedScratch& sc) {
    constexpr uint32_t S_THREADS = 512u;
    const uint32_t t = threadIdx.x;
    const uint32_t count = args.topk;
    if (count == 0u) return;

    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    auto* idx32 = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    auto* idx64 = static_cast<int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;

    topk_select_fp32::bm_sort_dynamic_emit<S_THREADS, 4u>(
        sc.bm, sc.wsum, args.vocab_size,
        [&](uint32_t* bm) {
            if (out_index_bytes == 8u && (count & 3u) == 0u && (reinterpret_cast<uintptr_t>(idx64) & 15u) == 0u) {
                const auto* in2 = reinterpret_cast<const longlong2*>(idx64);
                for (uint32_t v = t; v < (count >> 2); v += S_THREADS) {
                    const longlong2 a = in2[2u * v];
                    const longlong2 b = in2[2u * v + 1u];
                    const uint32_t c0 = uint32_t(a.x - offset), c1 = uint32_t(a.y - offset);
                    const uint32_t c2 = uint32_t(b.x - offset), c3 = uint32_t(b.y - offset);
                    atomicOr(&bm[c0 >> 5], 1u << (c0 & 31u));
                    atomicOr(&bm[c1 >> 5], 1u << (c1 & 31u));
                    atomicOr(&bm[c2 >> 5], 1u << (c2 & 31u));
                    atomicOr(&bm[c3 >> 5], 1u << (c3 & 31u));
                }
            } else if (out_index_bytes == 4u && (count & 3u) == 0u && (reinterpret_cast<uintptr_t>(idx32) & 15u) == 0u) {
                const uint32_t off32 = uint32_t(offset);
                const auto* in4 = reinterpret_cast<const uint4*>(idx32);
                for (uint32_t v = t; v < (count >> 2); v += S_THREADS) {
                    const uint4 c = in4[v];
                    const uint32_t c0 = c.x - off32, c1 = c.y - off32, c2 = c.z - off32, c3 = c.w - off32;
                    atomicOr(&bm[c0 >> 5], 1u << (c0 & 31u));
                    atomicOr(&bm[c1 >> 5], 1u << (c1 & 31u));
                    atomicOr(&bm[c2 >> 5], 1u << (c2 & 31u));
                    atomicOr(&bm[c3 >> 5], 1u << (c3 & 31u));
                }
            } else {
                for (uint32_t i = t; i < count; i += S_THREADS) {
                    const int64_t out_idx = out_index_bytes == 8u ? idx64[i] : int64_t(idx32[i]);
                    const uint32_t col = uint32_t(out_idx - offset);
                    atomicOr(&bm[col >> 5], 1u << (col & 31u));
                }
            }
        },
        [&](uint32_t pos, uint32_t col) { sc.out_s[pos] = col; });
    __syncthreads();
    if (out_index_bytes == 8u && (count & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(idx64) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(values) & 15u) == 0u) {
        auto* out2 = reinterpret_cast<longlong2*>(idx64);
        auto* val4 = reinterpret_cast<uint4*>(values);
        const auto* src4 = reinterpret_cast<const uint4*>(sc.out_s);
        for (uint32_t v = t; v < (count >> 2); v += S_THREADS) {
            const uint4 c = src4[v];
            const uint32_t v0 = input[c.x], v1 = input[c.y], v2 = input[c.z], v3 = input[c.w];
            out2[2u * v]      = {int64_t(c.x) + offset, int64_t(c.y) + offset};
            out2[2u * v + 1u] = {int64_t(c.z) + offset, int64_t(c.w) + offset};
            val4[v] = {v0, v1, v2, v3};
        }
        return;
    }
    if (out_index_bytes == 4u && (count & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(idx32) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(values) & 15u) == 0u) {
        const uint32_t off32 = uint32_t(offset);
        auto* out4 = reinterpret_cast<uint4*>(idx32);
        auto* val4 = reinterpret_cast<uint4*>(values);
        const auto* src4 = reinterpret_cast<const uint4*>(sc.out_s);
        for (uint32_t v = t; v < (count >> 2); v += S_THREADS) {
            const uint4 c = src4[v];
            const uint32_t v0 = input[c.x], v1 = input[c.y], v2 = input[c.z], v3 = input[c.w];
            uint4 o = c;
            if (off32 != 0u) { o.x += off32; o.y += off32; o.z += off32; o.w += off32; }
            out4[v] = o;
            val4[v] = {v0, v1, v2, v3};
        }
        return;
    }
    for (uint32_t i = t; i < count; i += S_THREADS) {
        const uint32_t col = sc.out_s[i];
        if (out_index_bytes == 8u) idx64[i] = int64_t(col) + offset;
        else idx32[i] = int32_t(int64_t(col) + offset);
        values[i] = input[col];
    }
}

__global__ PPU_FP32_LAUNCH_BOUNDS(LowVgprRecovery::THREADS, 2) void sort_outputs_by_index(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    const uint32_t row = blockIdx.x;
    Header* state = row_state(args, row);
    if (state->nan) return;
    __shared__ union {
        Bm8kCoalescedScratch bm8k;
        R10_8_6_4K_Scratch r10;
        LowVgprRecovery::Shared rec;
    } smem_u;
    if (args.topk <= 4096u && args.vocab_size <= 262144u) {
        sort_outputs_by_index_bm8k_coalesced(args, row, out_index_bytes, smem_u.bm8k);
        return;
    }
    if (args.topk <= 4096u && args.vocab_size <= (1u << 24)) {
        if (args.topk <= 2048u) sort_outputs_by_index_r10_8<2048u>(args, state, row, out_index_bytes, smem_u.r10);
        else sort_outputs_by_index_r10_8<4096u>(args, state, row, out_index_bytes, smem_u.r10);
        return;
    }
    auto& smem = smem_u.rec;
    auto* scratch = reinterpret_cast<uint64_t*>(state + 1);
    uint64_t* buf0 = scratch;
    uint64_t* buf1 = scratch + args.topk;
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    const auto* values = static_cast<const uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    const auto* idx32 = static_cast<const int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    const auto* idx64 = static_cast<const int64_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    for (uint32_t i = threadIdx.x; i < args.topk; i += LowVgprRecovery::THREADS) {
        const int64_t out_idx = out_index_bytes == 8u ? idx64[i] : int64_t(idx32[i]);
        const uint32_t col = uint32_t(out_idx - offset);
        const uint32_t bits = values[i];
        const uint32_t tagged_col = col | (bits == 0x80000000u ? 0x80000000u : 0u);
        buf0[i] = (uint64_t(canonical_key_from_bits(bits)) << 32) | tagged_col;
    }
    __syncthreads();
    LowVgprRecovery::sort_and_emit(args, smem, row, out_index_bytes, buf0, buf1);
}
template<bool SmallK>
__global__ PPU_FP32_LAUNCH_BOUNDS(RETRY_THREADS<SmallK>, 2) void retry_rows_and_sort_bm8k(
    TopkSelectArgs args, uint32_t out_index_bytes) {
    using Kernel = LowVgprRecovery;
    __shared__ union {
        typename Kernel::Shared rec;
        Bm8kCoalescedScratch bm8k;
    } smem_u;
    Header* state = row_state(args, blockIdx.x);
    if (state->nan) {
        signal_nan(args, blockIdx.x, out_index_bytes);
        return;
    }
    if (!state->above_top && state->count[0] == args.vocab_size) return;
    if (!state->retry) {
        sort_outputs_by_index_bm8k_coalesced(args, blockIdx.x, out_index_bytes, smem_u.bm8k);
        return;
    }
    retry_row_body<SmallK>(args, state, blockIdx.x, out_index_bytes, smem_u.rec);
    __syncthreads();
    sort_outputs_by_index_bm8k_coalesced(args, blockIdx.x, out_index_bytes, smem_u.bm8k);
}
}  // namespace topk_select_fp32::bucket

namespace topk_select_fp32 {
template<bool SmallK>
static void plan_bucket_passes(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes) {
    constexpr unsigned scan_items = SmallK ? bucket::SMALL_K_SCAN_ITEMS : bucket::LARGE_K_SCAN_ITEMS;
    constexpr unsigned tile = bucket::THREADS * scan_items;
    uint32_t rows = args.batch_size;
    dim3 tiles((args.vocab_size + tile - 1) / tile, rows);
    sequence.add(bucket::sample_bounds, rows, bucket::THREADS, 0, args, uint32_t(SmallK));
    sequence.add(bucket::partition_tiles<scan_items>, tiles, bucket::THREADS, 0, args);
    if (topk_increase(args))
        sequence.add(bucket::finish_buckets<SmallK, true>, dim3(bucket::BINS + 1, rows), bucket::THREADS, 0, args, out_index_bytes);
    else
        sequence.add(bucket::finish_buckets<SmallK, false>, dim3(bucket::BINS + 1, rows), bucket::THREADS, 0, args, out_index_bytes);
    if (!args.sorted_value && topk_increase(args) && args.topk <= 4096u && args.vocab_size <= 262144u) {
        // Fused retry + coalesced bm8k sort saves an entire 5th kernel launch!
        sequence.add(bucket::retry_rows_and_sort_bm8k<SmallK>, rows, bucket::RETRY_THREADS<SmallK>, 0, args, out_index_bytes);
        return;
    }
    sequence.add(bucket::retry_rows<SmallK>, rows, bucket::RETRY_THREADS<SmallK>, 0, args, out_index_bytes);
    if (!args.sorted_value && topk_increase(args)) {
        sequence.add(bucket::sort_outputs_by_index, rows, sampler::LowVgprRecovery::THREADS, 0, args, out_index_bytes);
    }
}
}  // namespace topk_select_fp32

namespace topk_select_fp32 {

constexpr uint32_t PIVOT_STATE_WORDS = 4;
constexpr uint32_t PIVOT_GREATER_CAPACITY_MULTIPLIER = 8;
constexpr uint32_t PIVOT_WORDS_PER_K = 2 * (PIVOT_GREATER_CAPACITY_MULTIPLIER + 1);
constexpr int64_t PIVOT_WORKSPACE_LIMIT_WORDS = (128 * 1024 * 1024) / sizeof(uint32_t);
constexpr uint32_t PIVOT_MASK_ALIGN = 256;

constexpr uint32_t pivot_mask_stride(uint32_t width, uint32_t batch, uint32_t k) {
    const uint32_t stride = ((width + 32 * PIVOT_MASK_ALIGN - 1) / (32 * PIVOT_MASK_ALIGN)) * PIVOT_MASK_ALIGN;
    const int64_t words = int64_t(batch) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * k + stride);
    return words <= PIVOT_WORKSPACE_LIMIT_WORDS ? stride : 0;
}

namespace pivot {

using sampler::FlaggedCandidates;
using sampler::LowVgprRecovery;
using sampler::RowScores;
using sampler::SavedCandidates;
using sampler::census_key;
using sampler::sampler_column;
using sampler::signal_nan;
using sampler::write_value_index_dyn;

struct Row {
    uint32_t pivot, greater, equal, nan;
};
static_assert(sizeof(Row) == PIVOT_STATE_WORDS * sizeof(uint32_t));
static_assert((PIVOT_GREATER_CAPACITY_MULTIPLIER + 1) * sizeof(uint64_t) ==
              PIVOT_WORDS_PER_K * sizeof(uint32_t));
static_assert(sizeof(Row) % sizeof(uint64_t) == 0);
static_assert(PIVOT_WORDS_PER_K * sizeof(uint32_t) % sizeof(uint64_t) == 0);

__device__ __forceinline__ Row* row_state(const TopkSelectArgs& args, uint32_t row) {
    return reinterpret_cast<Row*>(static_cast<uint32_t*>(args.ppu_workspace) +
                                  uint64_t(row) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk));
}

constexpr int THREADS = 256;
constexpr uint32_t FINISH_CAPACITY_MULTIPLIER = 4;
constexpr uint32_t FINISH_CAPACITY_MAX = 3072;
static_assert(PIVOT_GREATER_CAPACITY_MULTIPLIER > FINISH_CAPACITY_MULTIPLIER);
static_assert(PIVOT_MASK_ALIGN % THREADS == 0);

__device__ __forceinline__ uint32_t finish_capacity_limit(uint32_t k) {
    return min(FINISH_CAPACITY_MULTIPLIER * k, FINISH_CAPACITY_MAX);
}

__device__ __forceinline__ uint32_t* greater_masks(const TopkSelectArgs& args, uint32_t row, uint32_t stride) {
    auto* storage = static_cast<uint32_t*>(args.ppu_workspace);
    return storage + uint64_t(args.batch_size) * (PIVOT_STATE_WORDS + PIVOT_WORDS_PER_K * args.topk) +
           uint64_t(row) * stride;
}

__device__ __forceinline__ uint32_t rank_sample_key(uint32_t key, uint32_t* exchange) {
    const uint32_t tid = threadIdx.x;
    #pragma unroll
    for (uint32_t width = 2; width <= THREADS; width *= 2) {
        #pragma unroll
        for (uint32_t distance = width / 2; distance; distance /= 2) {
            uint32_t peer;
            if (distance < 32) {
                peer = __shfl_xor_sync(0xffffffffu, key, distance);
            } else {
                exchange[tid] = key;
                __syncthreads();
                peer = exchange[tid ^ distance];
                __syncthreads();
            }
            bool descending = (tid & width) == 0;
            bool first = (tid & distance) == 0;
            key = descending == first ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

template<bool MIDPOINT_VEC>
__global__ __launch_bounds__(THREADS) void estimate_pivot(TopkSelectArgs args) {
    __shared__ uint32_t exchange[THREADS];
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.x) * args.stride_input_batch;
    uint32_t key = 0;
    if constexpr (MIDPOINT_VEC) {
        constexpr uint32_t SAMPLE = 8192;
        constexpr uint32_t span = 256;
        constexpr uint32_t chunks = SAMPLE / span;
        #pragma unroll
        for (int j = 0; j < SAMPLE / (4 * THREADS); ++j) {
            uint32_t i = (threadIdx.x + j * THREADS) * 4;
            uint32_t base = (((i / span) * args.vocab_size + args.vocab_size / 2) / chunks) & ~3u;
            uint4 v = *reinterpret_cast<const uint4*>(input + base + i % span);
            key = max(key, max(max(census_key(v.x), census_key(v.y)), max(census_key(v.z), census_key(v.w))));
        }
        key = rank_sample_key(key, exchange);
        // Row-independent midpoint rank targeting ~1.48x K candidates (+3.3 sigma above K).
        const float lambda = (47.5f * float(args.topk)) / float(args.vocab_size);
        const float prob = 1.0f - __expf(-lambda);
        const uint32_t rank = min(uint32_t(THREADS - 1), uint32_t(prob * float(THREADS) + 0.5f));
        if (threadIdx.x == rank) *row_state(args, blockIdx.x) = {key, 0, 0, 0};
        return;
    }
    constexpr uint32_t SAMPLE = 4096;
    #pragma unroll
    for (int j = 0; j < SAMPLE / THREADS; ++j) {
        uint32_t i = threadIdx.x + j * THREADS;
        key = max(key, census_key(input[sampler_column<SAMPLE>(i, args.vocab_size, blockIdx.x)]));
    }
    key = rank_sample_key(key, exchange);
    uint32_t sample_hits = args.topk * SAMPLE;
    Row* state = row_state(args, blockIdx.x);
    uint32_t rank;
    if (args.topk == 512 && sample_hits > 16ull * args.vocab_size &&
        sample_hits <= 24ull * args.vocab_size) {
        rank = (7 * sample_hits - 1) / (4 * args.vocab_size);
    } else {
        uint32_t factor = sample_hits <= 16u * args.vocab_size ? 4 : 3;
        rank = (factor * sample_hits - 1) / (2 * args.vocab_size);
    }
    if (args.topk <= 512) rank += (rank + 7) / 8;
    if (threadIdx.x == rank) *state = {key, 0, 0, 0};
}

template<int VECTORS, int BLOCK_THREADS, bool NONNEGATIVE_PIVOT, bool FULL_TILE>
__device__ __forceinline__ void collect_tiles_impl(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    static_assert(VECTORS * 4 == 32 && PIVOT_MASK_ALIGN % BLOCK_THREADS == 0);
    Row* state = row_state(args, blockIdx.y);
    const auto* input = static_cast<const uint32_t*>(args.input) +
                        uint64_t(blockIdx.y) * args.stride_input_batch;
    uint32_t pivot = state->pivot;
    const uint32_t raw_pivot = NONNEGATIVE_PIVOT ? pivot ^ 0x80000000u : ~pivot;
    const uint32_t equal_mask = raw_pivot == 0 ? 0x7fffffffu : 0xffffffffu;

    uint32_t max_abs = 0;
    uint32_t greater = 0, equal = 0;
    #pragma unroll
    for (int j = 0; j < VECTORS; ++j) {
        uint32_t col = blockIdx.x * TILE + (threadIdx.x + j * BLOCK_THREADS) * 4;
        if (FULL_TILE || col < args.vocab_size) {
            uint4 v = *reinterpret_cast<const uint4*>(input + col);
            uint32_t bits[4]{v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t raw = bits[e];
                max_abs = max(max_abs, raw & 0x7fffffffu);
                bool gt, eq;
                if constexpr (NONNEGATIVE_PIVOT) {
                    gt = static_cast<int32_t>(raw) > static_cast<int32_t>(raw_pivot);
                    eq = (raw & equal_mask) == raw_pivot;
                } else {
                    gt = raw < raw_pivot;
                    eq = raw == raw_pivot;
                }
                greater |= uint32_t(gt) << (4 * j + e);
                equal |= uint32_t(eq) << (4 * j + e);
            }
        }
    }
    if (mask_stride)
        greater_masks(args, blockIdx.y, mask_stride)[blockIdx.x * BLOCK_THREADS + threadIdx.x] = greater;

    uint32_t flags = __ballot_sync(0xffffffffu, max_abs > 0x7f800000u);
    uint32_t lane = threadIdx.x & 31;
    if (flags && !lane) atomicExch(&state->nan, 1u);
    auto* pairs = reinterpret_cast<uint64_t*>(state + 1);
    if (!__any_sync(0xffffffffu, greater | equal)) return;
    uint32_t counts = (__popc(greater) << 16) | __popc(equal);
    uint32_t scan = warp_level_inclusive_prefix_sum(counts);
    uint32_t total = __shfl_sync(0xffffffffu, scan, 31);
    uint32_t gt_base = 0, eq_base = 0;
    if (lane == 0 && (total >> 16)) gt_base = atomicAdd(&state->greater, total >> 16);
    if (lane == 0 && (total & 65535)) eq_base = atomicAdd(&state->equal, total & 65535);
    uint32_t gt = __shfl_sync(0xffffffffu, gt_base, 0) + ((scan - counts) >> 16);
    uint32_t eq = __shfl_sync(0xffffffffu, eq_base, 0) + ((scan - counts) & 65535);
    const uint32_t capacity = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
    uint32_t mask = (gt < capacity ? greater : 0) | (eq < args.topk ? equal : 0);
    while (mask) {
        uint32_t pos = __ffs(mask) - 1;
        uint32_t col = blockIdx.x * TILE + (threadIdx.x + (pos / 4) * BLOCK_THREADS) * 4 + pos % 4;
        if (greater & (1u << pos)) {
            if (gt < capacity) pairs[gt] = (uint64_t(input[col]) << 32) | col;
            ++gt;
        } else {
            if (eq < args.topk) pairs[capacity + eq] = (uint64_t(input[col]) << 32) | col;
            ++eq;
        }
        mask &= mask - 1;
    }
}

template<int VECTORS, int BLOCK_THREADS = THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void collect_tiles(TopkSelectArgs args, uint32_t mask_stride) {
    constexpr int TILE = BLOCK_THREADS * VECTORS * 4;
    bool full = (blockIdx.x + 1) * TILE <= args.vocab_size;
    if (row_state(args, blockIdx.y)->pivot >= 0x80000000u) {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, true, true>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, true, false>(args, mask_stride);
    } else {
        if (full) collect_tiles_impl<VECTORS, BLOCK_THREADS, false, true>(args, mask_stride);
        else collect_tiles_impl<VECTORS, BLOCK_THREADS, false, false>(args, mask_stride);
    }
}

__device__ __forceinline__ bool needs_retry(const Row& state, uint32_t k, bool det = false) {
    (void)det;
    return state.greater > finish_capacity_limit(k) || state.greater + state.equal < k;
}

constexpr int FINISH_THREADS = THREADS;

template<int CAPACITY>
using CandidateSort = sail::cub::BlockRadixSort<uint32_t, FINISH_THREADS, CAPACITY / FINISH_THREADS, uint32_t>;

template<int CAPACITY>
struct PivotTieScratch {
    uint32_t keys[CAPACITY];
    uint32_t cols[CAPACITY];
};

// 2-pass 10+8 bit counting sort on <= 1024 columns (< 262,144) in 8 KiB shared memory (0 extra SMEM).
__device__ __forceinline__ void sort_pivot_indices_10_8_emit(
    const TopkSelectArgs& args, uint32_t row, uint32_t out_index_bytes,
    const uint32_t* input, uint32_t* buf_a, uint32_t* buf_b, uint32_t* wsum,
    uint32_t (&in_cols)[4]) {
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t k = args.topk;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) buf_a[t + j * 256u] = 0u;
    __syncthreads();
    uint32_t ds[4], loc[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = t + j * 256u;
        const uint32_t d = in_cols[j] & 1023u;
        ds[j] = d;
        loc[j] = i < k ? atomicAdd(&buf_a[d], 1u) : 0u;
    }
    __syncthreads();
    topk_select_fp32::r10_prefix_1024<FINISH_THREADS>(buf_a, wsum);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = t + j * 256u;
        if (i < k) buf_b[buf_a[ds[j]] + loc[j]] = in_cols[j];
    }
    __syncthreads();
    uint32_t vals[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = (warp * 4u + j) * 32u + lane;
        vals[j] = i < k ? buf_b[i] : 0u;
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) buf_a[t + j * 256u] = 0u;
    __syncthreads();
    topk_select_fp32::r10_warp_match_pass<FINISH_THREADS, 1024u, 256u, uint16_t>(
        vals, k, 10u, reinterpret_cast<uint16_t*>(buf_a), reinterpret_cast<uint16_t*>(buf_b), wsum, buf_a);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = t + j * 256u;
        if (i < k) {
            const uint32_t col = buf_a[i];
            write_value_index_dyn(args, row, i, col, input[col], out_index_bytes);
        }
    }
}

// The exact collector can retain more than k strictly higher scores. Select
// the boundary among those scores without sorting the winners.
__device__ void write_unsorted_topk(TopkSelectArgs args, const Row* state, uint32_t out_index_bytes) {
    constexpr uint32_t WARPS = FINISH_THREADS / 32;
    constexpr uint32_t ITEMS = FINISH_CAPACITY_MAX / FINISH_THREADS;
    static_assert(ITEMS <= 32 && FINISH_CAPACITY_MAX % FINISH_THREADS == 0);
    __shared__ RowShared<WARPS, false> scratch;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    const uint32_t count = state->greater;
    const uint32_t thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    uint32_t planes[32]{};
    uint32_t candidates = 0, lo = UINT32_MAX, hi = 0;
    #pragma unroll
    for (uint32_t item = 0; item < ITEMS; ++item) {
        const uint32_t i = item * FINISH_THREADS + thread;
        if (i < count) {
            const uint32_t key = ordered_key_from_bits(uint32_t(pairs[i] >> 32));
            planes[item] = key;
            candidates |= 1u << item;
            lo = min(lo, key);
            hi = max(hi, key);
        }
    }
    SelectedMask selected = select_topk_bitplane<WARPS>(
        planes, scratch, candidates, count, args.topk, lo, hi, warp, lane);
    const uint32_t row = blockIdx.x;
    const int64_t offset = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
    auto* values = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
    auto* indices = static_cast<uint8_t*>(args.output_index) +
                    uint64_t(row) * args.stride_output_index_batch * out_index_bytes;
    while (selected.mask) {
        const uint32_t item = __ffs(selected.mask) - 1;
        const uint64_t pair = pairs[item * FINISH_THREADS + thread];
        sampler::write_value_index_ptr(
            indices, values, selected.offset++, uint32_t(pair), uint32_t(pair >> 32), offset, out_index_bytes);
        selected.mask &= selected.mask - 1;
    }
}

template<int CAPACITY, bool DET = true, bool SORTED_VAL = true>
__device__ void write_sorted(TopkSelectArgs args, const Row* state, uint32_t count,
                             uint32_t out_index_bytes,
                             typename CandidateSort<CAPACITY>::TempStorage& temp,
                             PivotTieScratch<CAPACITY>& tie,
                             uint32_t* sm_edge) {
    constexpr int ITEMS = CAPACITY / FINISH_THREADS;
    const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
    const uint32_t row = blockIdx.x;
    const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
    uint32_t keys[ITEMS], indices[ITEMS];
    if constexpr (!DET) {
        uint32_t origin = state->pivot - 2;
        bool needs_all_bits = false;
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            uint32_t i = threadIdx.x + j * FINISH_THREADS;
            uint64_t pair = i < count ? pairs[i < state->greater ? i : equal_offset + i - state->greater] : sampler::INVALID_PAIR;
            uint32_t bits = uint32_t(pair >> 32);
            uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            keys[j] = i < count ? ordered - origin : 0;
            needs_all_bits |= keys[j] >= (1u << 24);
            indices[j] = uint32_t(pair);
        }
        if (__syncthreads_or(needs_all_bits)) {
            CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices);
        } else {
            CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, 24);
        }
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            uint32_t i = threadIdx.x + j * FINISH_THREADS;
            if (i < args.topk) {
                uint32_t ordered = keys[j] + origin;
                write_value_index_dyn(args, row, i, indices[j],
                                      ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu),
                                      out_index_bytes);
            }
        }
        return;
    }

    const auto* input = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    if constexpr (!SORTED_VAL) {
        if (count == args.topk) {
            if (args.topk <= 1024u && args.vocab_size <= (1u << 18)) {
                uint32_t in_cols[4];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                    in_cols[j] = i < count
                        ? uint32_t(pairs[i < state->greater ? i : equal_offset + i - state->greater])
                        : 0u;
                }
                sort_pivot_indices_10_8_emit(args, row, out_index_bytes, input, tie.keys, tie.cols, sm_edge, in_cols);
                return;
            }
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                if (i < count) {
                    const uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
                    const uint32_t col = uint32_t(pair);
                    indices[j] = col;
                    keys[j] = 0xffffffu - col;
                } else {
                    indices[j] = uint32_t(INT_MAX);
                    keys[j] = 0u;
                }
            }
            CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, 24);
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                if (i < args.topk) {
                    const uint32_t col = indices[j];
                    write_value_index_dyn(args, row, i, col, input[col], out_index_bytes);
                }
            }
            return;
        }
    }

    // Exact same coalesced SortDescendingBlockedToStriped as fast + uniform-key single-sort shortcut
    // + shared tie check & parallel local tie-run insertion sort.
    const uint32_t origin = state->pivot >= 2u ? (state->pivot - 2u) : 0u;
    constexpr uint32_t P_WARPS = FINISH_THREADS / 32u;
    const uint32_t p_lane = threadIdx.x & 31u, p_warp = threadIdx.x >> 5;
    uint32_t lo_k = 0xffffffffu, hi_k = 0u, max_col = 0u;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const uint32_t i = threadIdx.x + j * FINISH_THREADS;
        if (i < count) {
            const uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
            const uint32_t col = uint32_t(pair);
            indices[j] = col;
            max_col = max(max_col, col);
            const uint32_t k_off = canonical_key_from_bits(uint32_t(pair >> 32)) - origin;
            keys[j] = k_off;
            lo_k = min(lo_k, k_off);
            hi_k = max(hi_k, k_off);
        } else {
            indices[j] = uint32_t(INT_MAX);
            keys[j] = 0u;
        }
    }
    lo_k = __reduce_min_sync(0xffffffffu, lo_k);
    hi_k = __reduce_max_sync(0xffffffffu, hi_k);
    max_col = __reduce_max_sync(0xffffffffu, max_col);
    if (p_lane == 0u) {
        sm_edge[p_warp] = lo_k;
        sm_edge[P_WARPS + p_warp] = hi_k;
        sm_edge[2u * P_WARPS + p_warp] = max_col;
    }
    __syncthreads();
    lo_k = __reduce_min_sync(0xffffffffu, p_lane < P_WARPS ? sm_edge[p_lane] : 0xffffffffu);
    hi_k = __reduce_max_sync(0xffffffffu, p_lane < P_WARPS ? sm_edge[P_WARPS + p_lane] : 0u);
    max_col = __reduce_max_sync(0xffffffffu, p_lane < P_WARPS ? sm_edge[2u * P_WARPS + p_lane] : 0u);
    const int col_bits = min(25, max(2, 32 - int(__clz(max_col + 1u))));
    const uint32_t col_inv = (1u << col_bits) - 1u;
    if (lo_k == hi_k) {
        // Uniform keys: single tight-bit ascending-column sort instead of 3x 24-bit sorts!
        const uint32_t ord_const = lo_k + origin;
        const bool is_zero = ord_const == 0x80000000u;
        const uint32_t bits_const = ord_const ^ ((ord_const >> 31) ? 0x80000000u : 0xffffffffu);
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            keys[j] = i < count ? (col_inv - indices[j]) : 0u;
        }
        CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, col_bits);
        const int64_t row_off = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
        auto* row_vals = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
        void* row_idxs = static_cast<uint8_t*>(args.output_index) +
                         uint64_t(row) * args.stride_output_index_batch * out_index_bytes;
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            if (i < args.topk) {
                const uint32_t col = indices[j];
                sampler::write_value_index_ptr(row_idxs, row_vals, i, col,
                                               is_zero ? input[col] : bits_const, row_off, out_index_bytes);
            }
        }
        return;
    }
    const int val_bits = hi_k >= (1u << 24) ? 32 : 24;
    CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, val_bits);
    const bool any_smem = sampler::detect_smem_tie_needed<FINISH_THREADS, uint32_t(ITEMS)>(keys, count, sm_edge);
    bool long_run = false;
    if (!any_smem) {
        // Resolve isolated in-warp length-2 ties purely in registers (0 SMEM spill).
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            const uint32_t col = sampler::resolve_inwarp_pair_tie(keys[j], indices[j], i, count);
            if constexpr (!SORTED_VAL) {
                indices[j] = col;
            } else if (i < args.topk) {
                const uint32_t ordered = keys[j] + origin;
                const uint32_t bits = (ordered == 0x80000000u)
                    ? input[col]
                    : (ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
                write_value_index_dyn(args, row, i, col, bits, out_index_bytes);
            }
        }
        if constexpr (SORTED_VAL) return;
    }
    if (any_smem) {
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            tie.keys[i] = keys[j];
            tie.cols[i] = indices[j];
        }
        __syncthreads();
        long_run = sampler::sort_short_tie_runs_smem<FINISH_THREADS, uint32_t(ITEMS)>(
            tie.keys, tie.cols, count, args.topk);
    }
    if (!any_smem || !__syncthreads_or(long_run)) {
        if constexpr (!SORTED_VAL) {
            if (args.topk <= 1024u && args.vocab_size <= (1u << 18)) {
                uint32_t in_cols[4];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                    in_cols[j] = i < args.topk ? (any_smem ? tie.cols[i] : indices[j]) : 0u;
                }
                __syncthreads();
                sort_pivot_indices_10_8_emit(args, row, out_index_bytes, input, tie.keys, tie.cols, sm_edge, in_cols);
                return;
            }
            if (any_smem) {
                #pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                    const uint32_t col = i < args.topk ? tie.cols[i] : uint32_t(INT_MAX);
                    indices[j] = col;
                    keys[j] = i < args.topk ? (0xffffffu - col) : 0u;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                    const uint32_t col = i < args.topk ? indices[j] : uint32_t(INT_MAX);
                    indices[j] = col;
                    keys[j] = i < args.topk ? (0xffffffu - col) : 0u;
                }
            }
            __syncthreads();
            CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, 24);
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                if (i < args.topk) {
                    const uint32_t col = indices[j];
                    write_value_index_dyn(args, row, i, col, input[col], out_index_bytes);
                }
            }
            return;
        }
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            if (i < args.topk) {
                const uint32_t col = any_smem ? tie.cols[i] : indices[j];
                const uint32_t ordered = (any_smem ? tie.keys[i] : keys[j]) + origin;
                const uint32_t bits = (ordered == 0x80000000u)
                    ? input[col]
                    : (ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
                write_value_index_dyn(args, row, i, col, bits, out_index_bytes);
            }
        }
        return;
    }

    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const uint32_t i = threadIdx.x + j * FINISH_THREADS;
        if (i < count) {
            const uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
            const uint32_t col = uint32_t(pair);
            indices[j] = col;
            keys[j] = col_inv - col;
        } else {
            indices[j] = uint32_t(INT_MAX);
            keys[j] = 0u;
        }
    }
    CandidateSort<CAPACITY>(temp).SortDescending(keys, indices, 0, col_bits);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (indices[j] != uint32_t(INT_MAX)) {
            keys[j] = canonical_key_from_bits(input[indices[j]]) - origin;
        } else {
            keys[j] = 0u;
        }
    }
    CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, val_bits);
    if constexpr (!SORTED_VAL) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
            keys[j] = i < args.topk ? (col_inv - indices[j]) : 0u;
        }
        CandidateSort<CAPACITY>(temp).SortDescendingBlockedToStriped(keys, indices, 0, col_bits);
    }
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const uint32_t i = threadIdx.x + j * FINISH_THREADS;
        if (i < args.topk) {
            const uint32_t col = indices[j];
            write_value_index_dyn(args, row, i, col, input[col], out_index_bytes);
        }
    }
}

template<bool DET = true, bool SORTED_VAL = true>
__global__ __launch_bounds__(FINISH_THREADS) void finish_pivot_candidates(TopkSelectArgs args, uint32_t mode_packed) {
    const uint32_t out_index_bytes = mode_packed & 0xffu;
    const Row* state = row_state(args, blockIdx.x);
    if (state->nan) {
        signal_nan(args, blockIdx.x, out_index_bytes);
        return;
    }
    if (needs_retry(*state, args.topk, DET)) return;
    uint32_t count = DET
        ? (state->greater < args.topk ? state->greater + state->equal : state->greater)
        : max(args.topk, state->greater);
    if constexpr (!DET) {
        if (count == args.topk) {
            const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
            bool direct_write = true;
            if constexpr (SORTED_VAL) {
                uint32_t first = state->greater ? canonical_key_from_bits(uint32_t(pairs[0] >> 32)) : 0;
                bool differs = false;
                for (uint32_t i = threadIdx.x; i < state->greater; i += FINISH_THREADS)
                    differs |= canonical_key_from_bits(uint32_t(pairs[i] >> 32)) != first;
                direct_write = !__syncthreads_or(differs);
            }
            if (direct_write) {
                uint32_t row = blockIdx.x;
                const uint32_t equal_offset = PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
                for (uint32_t i = threadIdx.x; i < count; i += FINISH_THREADS) {
                    uint64_t pair = pairs[i < state->greater ? i : equal_offset + i - state->greater];
                    write_value_index_dyn(args, row, i, uint32_t(pair), uint32_t(pair >> 32), out_index_bytes);
                }
                return;
            }
        }
    }
    if constexpr (!DET && !SORTED_VAL) {
        write_unsorted_topk(args, state, out_index_bytes);
        return;
    } else {
        __shared__ union {
            CandidateSort<1024>::TempStorage small;
            CandidateSort<1280>::TempStorage n1280;
            CandidateSort<1536>::TempStorage n1536;
            CandidateSort<1792>::TempStorage n1792;
            CandidateSort<2048>::TempStorage medium;
            CandidateSort<3072>::TempStorage large;
            PivotTieScratch<1024> tie_small;
            PivotTieScratch<1280> tie_n1280;
            PivotTieScratch<1536> tie_n1536;
            PivotTieScratch<1792> tie_n1792;
            PivotTieScratch<2048> tie_medium;
            PivotTieScratch<3072> tie_large;
        } temp;
        __shared__ uint32_t sm_edge[DET ? (FINISH_CAPACITY_MAX / 32u) : 1u];
        if constexpr (DET) {
            if (state->greater < args.topk && state->equal > args.topk) {
                const uint32_t row = blockIdx.x;
                const uint32_t greater = state->greater;
                const uint32_t need = args.topk - greater;
                const uint32_t pivot_key = state->pivot;
                const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
                const uint32_t width = args.vocab_size;
                if (greater == 0u && state->equal == width) {
                    for (uint32_t col = threadIdx.x; col < args.topk; col += FINISH_THREADS) {
                        write_value_index_dyn(args, row, col, col, scores[col], out_index_bytes);
                    }
                    return;
                }
                const auto* pairs = reinterpret_cast<const uint64_t*>(state + 1);
                const int64_t row_off = args.output_idx_offset ? int64_t(args.output_idx_offset[row]) : 0;
                auto* row_vals = static_cast<uint32_t*>(args.output_value) + uint64_t(row) * args.stride_output_value_batch;
                void* row_idxs = static_cast<uint8_t*>(args.output_index) +
                                 uint64_t(row) * args.stride_output_index_batch * out_index_bytes;
                if constexpr (SORTED_VAL) {
                    if (greater > 0u) {
                        auto sub_args = args;
                        sub_args.topk = greater;
                        write_sorted<1024, true, true>(sub_args, state, greater, out_index_bytes,
                                                       temp.small, temp.tie_small, sm_edge);
                        __syncthreads();
                    }
                    sampler::scan_emit_equal_4stripe<FINISH_THREADS>(
                        scores, width, pivot_key, need, sm_edge,
                        [&](uint32_t pos, uint32_t col, uint32_t raw) {
                            sampler::write_value_index_ptr(row_idxs, row_vals, greater + pos, col, raw, row_off, out_index_bytes);
                        });
                    return;
                } else {
                    for (uint32_t i = threadIdx.x; i < greater; i += FINISH_THREADS) {
                        temp.tie_small.cols[i] = uint32_t(pairs[i]);
                    }
                    sampler::scan_emit_equal_4stripe<FINISH_THREADS>(
                        scores, width, pivot_key, need, sm_edge,
                        [&](uint32_t pos, uint32_t col, uint32_t /*raw*/) {
                            temp.tie_small.cols[greater + pos] = col;
                        });
                    __syncthreads();
                    uint32_t in_cols[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                        in_cols[j] = i < args.topk ? temp.tie_small.cols[i] : 0u;
                    }
                    __syncthreads();
                    if (args.topk <= 1024u && width <= (1u << 18)) {
                        sort_pivot_indices_10_8_emit(args, row, out_index_bytes, scores,
                                                     temp.tie_small.keys, temp.tie_small.cols, sm_edge, in_cols);
                    } else {
                        uint32_t keys4[4], cols4[4];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                            cols4[j] = i < args.topk ? in_cols[j] : uint32_t(INT_MAX);
                            keys4[j] = i < args.topk ? (0xffffffu - in_cols[j]) : 0u;
                        }
                        CandidateSort<1024>(temp.small).SortDescendingBlockedToStriped(keys4, cols4, 0, 24);
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t i = threadIdx.x + j * FINISH_THREADS;
                            if (i < args.topk) {
                                const uint32_t col = cols4[j];
                                write_value_index_dyn(args, row, i, col, scores[col], out_index_bytes);
                            }
                        }
                    }
                    return;
                }
            }
        }
        if (count <= 1024) write_sorted<1024, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.small, temp.tie_small, sm_edge);
        else if (count <= 1280) write_sorted<1280, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.n1280, temp.tie_n1280, sm_edge);
        else if (count <= 1536) write_sorted<1536, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.n1536, temp.tie_n1536, sm_edge);
        else if (count <= 1792) write_sorted<1792, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.n1792, temp.tie_n1792, sm_edge);
        else if (count <= 2048) write_sorted<2048, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.medium, temp.tie_medium, sm_edge);
        else write_sorted<3072, DET, SORTED_VAL>(args, state, count, out_index_bytes, temp.large, temp.tie_large, sm_edge);
    }
}

template<typename Kernel, uint32_t ScanThreads>
__device__ __forceinline__ bool recover_greater_mask_collect(
    const TopkSelectArgs& args, typename Kernel::Shared& smem, Row* state, uint32_t row,
    uint32_t mask_stride, uint32_t out_index_bytes) {
    constexpr uint32_t tile = 32 * ScanThreads;
    const uint32_t words = ((args.vocab_size + tile - 1) / tile) * ScanThreads;
    const auto* masks = greater_masks(args, row, mask_stride);
    auto column = [](uint32_t word, uint32_t bit) {
        return (word / ScanThreads) * tile + ((bit / 4) * ScanThreads + word % ScanThreads) * 4 + bit % 4;
    };
    const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* scratch = reinterpret_cast<uint64_t*>(state + 1);
    return Kernel::collect_only(args, smem, row, out_index_bytes,
                                FlaggedCandidates{scores, masks, words, column},
                                scratch);
}

template<typename Kernel, uint32_t ScanThreads>
__device__ __forceinline__ void recover_row(TopkSelectArgs args, typename Kernel::Shared& smem,
                                            Row* state, uint32_t row,
                                            uint32_t mask_stride, uint32_t out_index_bytes) {
    const uint32_t greater = state->greater;
    auto* pairs = reinterpret_cast<uint64_t*>(state + 1);
    uint64_t* buf0 = pairs;
    uint64_t* buf1 = pairs + args.topk;
    bool need_sort = false;
    const bool det = topk_increase(args);
    if (det && greater < args.topk && state->equal > args.topk) {
        // Known exact threshold (`state->pivot`) and all `greater < K` pairs already collected!
        // Single forward chunked scan finds the first `need = K - greater` equal columns with early exit.
        const uint32_t tid = threadIdx.x;
        const uint32_t need = args.topk - greater;
        const uint32_t pivot_key = state->pivot;
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        const uint32_t width = args.vocab_size;
        need_sort = args.sorted_value || det;
        buf0 = pairs + PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
        buf1 = pairs;
        if (greater == 0u && state->equal == width) {
            for (uint32_t col = tid; col < args.topk; col += Kernel::THREADS) {
                write_value_index_dyn(args, row, col, col, scores[col], out_index_bytes);
            }
            __syncthreads();
            return;
        }
        for (uint32_t i = tid; i < greater; i += Kernel::THREADS) {
            const uint64_t pr = pairs[i];
            const uint32_t col = uint32_t(pr);
            const uint32_t bits = uint32_t(pr >> 32);
            if (need_sort) {
                const uint32_t scol = col | (bits == 0x80000000u ? 0x80000000u : 0u);
                buf0[i] = (uint64_t(canonical_key_from_bits(bits)) << 32) | scol;
            } else {
                write_value_index_dyn(args, row, i, col, bits, out_index_bytes);
            }
        }
        __syncthreads();
        const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t base = 0u; base < width && eq_so_far < need; base += Kernel::THREADS * 4u) {
            const uint32_t col0 = base + tid * 4u;
            uint32_t b[4]{0u, 0u, 0u, 0u};
            if (aligned && col0 + 3u < width) {
                const uint4 v = *reinterpret_cast<const uint4*>(scores + col0);
                b[0] = v.x; b[1] = v.y; b[2] = v.z; b[3] = v.w;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) if (col0 + j < width) b[j] = scores[col0 + j];
            }
            uint32_t eq_mask = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col0 + j < width && canonical_key_from_bits(b[j]) == pivot_key) eq_mask |= 1u << j;
            }
            if (__syncthreads_or(eq_mask != 0u)) {
                const auto p = topk_select_common::block_prefix(smem.warp_cnt, uint32_t(__popc(eq_mask)));
                uint32_t cur = eq_so_far + p.exclusive;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if ((eq_mask >> j) & 1u) {
                        if (cur < need) {
                            const uint32_t col = col0 + j;
                            const uint32_t pos = greater + cur;
                            if (need_sort) {
                                const uint32_t scol = col | (b[j] == 0x80000000u ? 0x80000000u : 0u);
                                buf0[pos] = (uint64_t(pivot_key) << 32) | scol;
                            } else {
                                write_value_index_dyn(args, row, pos, col, b[j], out_index_bytes);
                            }
                        }
                        ++cur;
                    }
                }
                eq_so_far += min(p.total, need - eq_so_far);
            }
        }
        __syncthreads();
    } else if (greater > finish_capacity_limit(args.topk) && greater <= PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk) {
        buf0 = pairs + PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk;
        buf1 = pairs;
        need_sort = Kernel::collect_only(args, smem, row, out_index_bytes,
                                         SavedCandidates{static_cast<const uint64_t*>(pairs), greater},
                                         buf0);
    } else if (mask_stride && greater > PIVOT_GREATER_CAPACITY_MULTIPLIER * args.topk &&
               greater <= args.vocab_size / 4) {
        need_sort = recover_greater_mask_collect<Kernel, ScanThreads>(args, smem, state, row, mask_stride, out_index_bytes);
    } else {
        const auto* scores = static_cast<const uint32_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
        need_sort = Kernel::collect_only(args, smem, row, out_index_bytes,
                                         RowScores{scores, args.vocab_size},
                                         buf0);
    }
    if (need_sort) {
        Kernel::sort_and_emit(args, smem, row, out_index_bytes, buf0, buf1);
    }
}

struct RetryStorage {
    LowVgprRecovery::Shared smem;
    uint32_t retries;
};

template<uint32_t RowsPerCta, uint32_t ScanThreads>
__global__ __launch_bounds__(512, 1) void retry_rows(TopkSelectArgs args, uint32_t packed_stride) {
    const uint32_t mask_stride = packed_stride >> 1;
    const uint32_t out_index_bytes = (packed_stride & 1u) ? 8u : 4u;
    using Kernel = LowVgprRecovery;
    __shared__ RetryStorage storage;
    auto& smem = storage.smem;
    const bool det = topk_increase(args);
    if constexpr (RowsPerCta == 1) {
        Row* state = row_state(args, blockIdx.x);
        if (state->nan || !needs_retry(*state, args.topk, det)) return;
        recover_row<Kernel, ScanThreads>(args, smem, state, blockIdx.x, mask_stride, out_index_bytes);
    } else {
        auto& retries = storage.retries;
        const uint32_t first = blockIdx.x * RowsPerCta;
        if (threadIdx.x < 32) {
            const uint32_t row = first + threadIdx.x;
            bool failed = false;
            if (threadIdx.x < RowsPerCta && row < args.batch_size) {
                const Row* state = row_state(args, row);
                failed = !state->nan && needs_retry(*state, args.topk, det);
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, failed);
            if (threadIdx.x == 0) retries = mask;
        }
        __syncthreads();
        for (uint32_t mask = retries; mask; mask &= mask - 1) {
            const uint32_t row = first + __ffs(mask) - 1;
            recover_row<Kernel, ScanThreads>(args, smem, row_state(args, row), row, mask_stride, out_index_bytes);
            __syncthreads();
        }
    }
}

}  // namespace pivot

static void plan_row_split_pivot(KernelSequence& sequence, const TopkSelectArgs& args, uint32_t out_index_bytes) {
    const uint32_t mask_stride = pivot_mask_stride(args.vocab_size, args.batch_size, args.topk);
    const uint32_t packed_stride = (mask_stride << 1) | uint32_t(out_index_bytes == 8u);
    const bool large_score_matrix = args.batch_size >= 512 ||
        uint64_t(args.batch_size) * args.vocab_size >= 256ull * 160 * 1024;
    const uint32_t large = uint32_t(large_score_matrix && args.topk == 1024 &&
                                    args.topk * 4096u > 16u * args.vocab_size);
    auto launch = [&]<bool LARGE>() {
        constexpr int vectors = 8;
        constexpr int scan_threads = LARGE ? 32 : pivot::THREADS;
        constexpr int tile = scan_threads * vectors * 4;
        constexpr uint32_t rows_per_retry = LARGE ? 16 : 1;
        sequence.add(pivot::estimate_pivot<LARGE>, args.batch_size, pivot::THREADS, 0, args);
        dim3 tiles((args.vocab_size + tile - 1) / tile, args.batch_size);
        sequence.add(pivot::collect_tiles<vectors, scan_threads>, tiles, scan_threads, 0, args, mask_stride);
        if (topk_increase(args)) {
            if (args.sorted_value)
                sequence.add(pivot::finish_pivot_candidates<true, true>, args.batch_size, pivot::FINISH_THREADS, 0,
                             args, (uint32_t(LARGE) << 8) | out_index_bytes);
            else
                sequence.add(pivot::finish_pivot_candidates<true, false>, args.batch_size, pivot::FINISH_THREADS, 0,
                             args, (uint32_t(LARGE) << 8) | out_index_bytes);
        } else if (args.sorted_value) {
            sequence.add(pivot::finish_pivot_candidates<false, true>, args.batch_size, pivot::FINISH_THREADS, 0,
                         args, (uint32_t(LARGE) << 8) | out_index_bytes);
        } else {
            sequence.add(pivot::finish_pivot_candidates<false, false>, args.batch_size, pivot::FINISH_THREADS, 0,
                         args, (uint32_t(LARGE) << 8) | out_index_bytes);
        }
        if (LARGE && topk_increase(args) && args.batch_size <= 2048u) {
            sequence.add(pivot::retry_rows<1, scan_threads>, args.batch_size, 512, 0,
                         args, packed_stride);
        } else {
            const uint32_t retry_groups = (args.batch_size + rows_per_retry - 1) / rows_per_retry;
            sequence.add(pivot::retry_rows<rows_per_retry, scan_threads>, retry_groups, 512, 0,
                         args, packed_stride);
        }
    };
    if (large) launch.template operator()<true>();
    else launch.template operator()<false>();
}

}  // namespace topk_select_fp32
