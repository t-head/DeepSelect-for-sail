// SPDX-License-Identifier: Apache-2.0
// Adapted for PPU from SGLang TopK V2 exact mode.
// Copyright 2023-2024 SGLang Team.
// See README.md for upstream references and third_party/sglang/LICENSE-SGLang.
// SGLang's topk_v2.cuh at b2fc1268302b0083b59e377d1491864567e897c6 credits these reference implementations:
// https://github.com/vllm-project/vllm/blob/a8c6ee9b787d273916206a29b77feebadb80c368/csrc/persistent_topk.cuh
// https://github.com/flashinfer-ai/flashinfer/blob/c2b4db2b1a84448d802f0e6ac445243312bd6a4c/include/flashinfer/topk.cuh
constexpr unsigned THREADS = PPU_TOPK_THREADS, BINS = 256, CAP = SGLANG_LOCAL_CAPACITY;
constexpr unsigned WARPS = THREADS / 32;
struct Histogram {
    unsigned data[BINS];
    __device__ unsigned& operator[](unsigned i) { return data[i]; }
};
__device__ uint4 load4(const unsigned* x, unsigned i, unsigned len) {
    if (i + 3 < len && (reinterpret_cast<uintptr_t>(x + i) & 15) == 0)
        return *reinterpret_cast<const uint4*>(x + i);
    return {i < len ? x[i] : 0u, i + 1 < len ? x[i+1] : 0u, i + 2 < len ? x[i+2] : 0u, i + 3 < len ? x[i+3] : 0u};
}
// Mode 1 permits any equal-value indices: -0 and +0 may have distinct
// tie-breaking keys, as in SGLang's extract_exact_bin. No FP32 value is rounded.
__device__ __forceinline__ unsigned key_from_bits(unsigned bits) {
    return bits ^ (unsigned(int(bits) >> 31) | 0x80000000u);
}
using topk_select_common::is_nan_bits;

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

struct Shared {
    Histogram hist;
    unsigned keys[CAP], indices[CAP], warps[WARPS], minimum[WARPS];
    unsigned threshold, above, equal, nan, write, count, eqwrite;
};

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

// Suffix scan of histogram groups. The one group containing rank k writes
// the exact threshold and counts; all threads take the same barriers.
template<unsigned N, typename S>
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

struct RadixRank {
    Histogram hist;
    unsigned warps[WARPS];
    unsigned threshold, above, equal;
};


// The caller synchronizes after all warp-private histogram updates.
__device__ __forceinline__ void select_warp_histogram_digit(
    RadixRank& rank, const unsigned* histogram, unsigned tid, unsigned remaining) {
    if (tid < BINS) {
        unsigned total = 0;
        #pragma unroll
        for (unsigned w = 0; w < WARPS; ++w) total += histogram[w * (BINS + 1) + tid];
        rank.hist[tid] = total;
    }
    __syncthreads();
    select_hist<BINS>(rank, remaining);
}

struct CoarseHistogram {
    unsigned* data;

    __device__ __forceinline__ unsigned& operator[](unsigned bin) const {
        // Within a 32-bin group the low three bits are permuted together.
        // A stride-eight suffix-scan warp then visits each bank once.
        return data[bin ^ ((bin >> 5) & 7u)];
    }
};

struct RadixRankView {
    CoarseHistogram hist;
    unsigned (&warps)[WARPS];
    unsigned& threshold;
    unsigned& above;
    unsigned& equal;
};

__device__ __forceinline__ unsigned short_coarse_bin(unsigned bits) {
    const unsigned half = __half_as_ushort(__float2half_rn(__uint_as_float(bits)));
    return ((half & 0x8000u) ? (half ^ 0xffffu) : (half ^ 0x8000u)) >> 5;
}

template<typename Visit>
__device__ __forceinline__ void visit_vectorized_row(const unsigned* input, unsigned length,
                                                    unsigned head, unsigned vectors, Visit visit) {
    const unsigned tid = threadIdx.x;
    const auto* middle = reinterpret_cast<const uint4*>(input + head);
    for (unsigned v = tid; v < vectors; v += THREADS) {
        const uint4 bits = middle[v];
        visit(bits.x);
        visit(bits.y);
        visit(bits.z);
        visit(bits.w);
    }
    const unsigned tail = head + 4u * vectors + tid;
    if (tid < head) visit(input[tid]);
    if (tail < length) visit(input[tail]);
}

template<typename Index, bool Resident = false, bool Vectorized = false,
         bool AggregateFirstDigit = false>
__global__ __launch_bounds__(THREADS, 1) void fixed_radix_topk(TopkSelectArgs args) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const int end = args.end_ptr[row];
    if (end < 0 || unsigned(end) > args.vocab_size) {
        if (tid == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const unsigned length = end;
    const auto* input = static_cast<const unsigned*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    const unsigned head = Vectorized ? min(length, unsigned((0u - (reinterpret_cast<uintptr_t>(input) / 4u)) & 3u)) : 0u;
    const unsigned vectors = (length - head) / 4u;
    const auto reject_nan = [&] {
        if (tid == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
    };
    __shared__ unsigned histogram[WARPS * (BINS + 1)];
    if (length <= args.topk) {
        bool have_nan = false;
        if constexpr (Vectorized)
            visit_vectorized_row(input, length, head, vectors, [&](unsigned bits) { have_nan |= is_nan_bits(bits); });
        else
            for (unsigned i = tid; i < length; i += THREADS) have_nan |= is_nan_bits(input[i]);
        bool row_has_nan;
        if constexpr (Resident && Vectorized) {
            // This branch ends before the histogram is used. Publish one
            // vote per warp in separate banks, then let each warp read them.
            const unsigned lane = tid % 32;
            const bool warp_has_nan = __any_sync(0xffffffffu, have_nan);
            if (lane == 0) histogram[tid / 32] = warp_has_nan;
            __syncthreads();
            row_has_nan = __any_sync(0xffffffffu, lane < WARPS && histogram[lane] != 0u);
        } else {
            row_has_nan = __syncthreads_or(have_nan);
        }
        if (row_has_nan) reject_nan();
        else write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
        return;
    }

    __shared__ RadixRank rank;
    const unsigned warp = tid / 32, lane = tid % 32;
    constexpr unsigned KEYS_PER_THREAD = Resident ? FIXED_RADIX_RESIDENT_CAPACITY / THREADS : 1;
    static_assert(!Resident || FIXED_RADIX_RESIDENT_CAPACITY % THREADS == 0);
    const bool keep_keys = Resident && length >= 4096;
    unsigned keys[KEYS_PER_THREAD];
    bool loaded_nan = false;
    unsigned head_key = 0, tail_key = 0;
    const unsigned tail = head + 4u * vectors + tid;
    if (keep_keys) {
        // Keep each lane's coalesced stripe in registers across the four rank passes.
        if constexpr (Vectorized && Resident) {
            const uintptr_t middle = reinterpret_cast<uintptr_t>(input + head);
            const auto consume = [&](unsigned j, uint4 bits) {
                loaded_nan |= is_nan_bits(bits.x) || is_nan_bits(bits.y) || is_nan_bits(bits.z) || is_nan_bits(bits.w);
                keys[j * 4] = key_from_bits(bits.x);
                keys[j * 4 + 1] = key_from_bits(bits.y);
                keys[j * 4 + 2] = key_from_bits(bits.z);
                keys[j * 4 + 3] = key_from_bits(bits.w);
            };
            static_assert(KEYS_PER_THREAD % 8 == 0);
            #pragma unroll
            for (unsigned j = 0; j < KEYS_PER_THREAD / 4; j += 2) {
                const unsigned first = j * THREADS + tid, second = first + THREADS;
                uint4 a{}, b{};
                // Issue both independent loads before inspecting either result.
                // Each vector keeps its original per-lane boundary predicate.
                asm volatile(
                    "{ .reg .pred p; .reg .pred q;\n"
                    "  ppu.cmpp.ne.b32 p, %10, 0;\n"
                    "  ppu.cmpp.ne.b32 q, %11, 0;\n"
                    "  @p ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
                    "  @q ppu.ld.global.v4.u32 {%4, %5, %6, %7}, [%9]; }\n"
                    : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w),
                      "+r"(b.x), "+r"(b.y), "+r"(b.z), "+r"(b.w)
                    : "l"(middle + first * sizeof(uint4)), "l"(middle + second * sizeof(uint4)),
                      "r"(int(first < vectors)), "r"(int(second < vectors))
                    : "memory");
                consume(j, a);
                consume(j + 1, b);
            }
            const unsigned head_bits = tid < head ? input[tid] : 0u;
            const unsigned tail_bits = tail < length ? input[tail] : 0u;
            loaded_nan |= is_nan_bits(head_bits) || is_nan_bits(tail_bits);
            head_key = key_from_bits(head_bits);
            tail_key = key_from_bits(tail_bits);
        } else {
            #pragma unroll
            for (unsigned j = 0; j < KEYS_PER_THREAD; ++j) {
                const unsigned i = j * THREADS + tid;
                const unsigned bits = i < length ? input[i] : 0u;
                loaded_nan |= is_nan_bits(bits);
                keys[j] = key_from_bits(bits);
            }
        }
    }
    if constexpr (Resident && Vectorized) {
        if (keep_keys) {
            static_assert(KEYS_PER_THREAD >= 32 && KEYS_PER_THREAD + 2 <= 64 &&
                          FIXED_RADIX_RESIDENT_CAPACITY < 65536);
            if (__syncthreads_or(loaded_nan)) {
                reject_nan();
                return;
            }

            unsigned low_planes[32], high_planes[32]{};
            uint64_t equal = 0;
            #pragma unroll
            for (unsigned j = 0; j < KEYS_PER_THREAD; ++j) {
                const bool valid = (j / 4) * THREADS + tid < vectors;
                equal |= uint64_t(valid) << j;
                if (j < 32) low_planes[j] = keys[j];
                else high_planes[j - 32] = keys[j];
            }
            high_planes[KEYS_PER_THREAD - 32] = head_key;
            high_planes[KEYS_PER_THREAD - 31] = tail_key;
            equal |= uint64_t(tid < head) << KEYS_PER_THREAD;
            equal |= uint64_t(tail < length) << (KEYS_PER_THREAD + 1);
            transpose_radix_keys(low_planes);
            transpose_radix_keys(high_planes);

            __shared__ unsigned ones[WARPS];
            uint64_t greater = 0;
            unsigned remaining = args.topk;
            unsigned prefix_count = length;
            // Once every key in the selected prefix is needed, all lower bits
            // are irrelevant to membership in the unsorted output.
            #pragma unroll
            for (int shift = 30; shift >= 0; shift -= 2) {
                const uint64_t low = (uint64_t(high_planes[shift]) << 32) | low_planes[shift];
                const uint64_t high = (uint64_t(high_planes[shift + 1]) << 32) | low_planes[shift + 1];
                const uint64_t three = equal & high & low;
                const uint64_t two = equal & high & ~low;
                const uint64_t one = equal & ~high & low;
                const unsigned packed = (unsigned(__popcll(two)) << 16) | unsigned(__popcll(three));
                const unsigned warp_counts = __reduce_add_sync(0xffffffffu, packed);
                const unsigned warp_ones = __reduce_add_sync(0xffffffffu, unsigned(__popcll(one)));
                if (lane == 0) {
                    rank.warps[warp] = warp_counts;
                    ones[warp] = warp_ones;
                }
                __syncthreads();
                const unsigned block_counts = __reduce_add_sync(0xffffffffu, lane < WARPS ? rank.warps[lane] : 0u);
                const unsigned c1 = __reduce_add_sync(0xffffffffu, lane < WARPS ? ones[lane] : 0u);
                __syncthreads();
                const unsigned c3 = block_counts & 65535u;
                const unsigned c2 = block_counts >> 16;
                if (remaining <= c3) {
                    equal = three;
                    prefix_count = c3;
                } else if (remaining <= c3 + c2) {
                    greater |= three;
                    equal = two;
                    remaining -= c3;
                    prefix_count = c2;
                } else if (remaining <= c3 + c2 + c1) {
                    greater |= three | two;
                    equal = one;
                    remaining -= c3 + c2;
                    prefix_count = c1;
                } else {
                    greater |= three | two | one;
                    equal &= ~(high | low);
                    remaining -= c3 + c2 + c1;
                    prefix_count -= c3 + c2 + c1;
                }
                if (remaining == prefix_count) break;
            }

            const unsigned counts = (unsigned(__popcll(greater)) << 16) | unsigned(__popcll(equal));
            const auto positions = topk_select_common::block_prefix<false>(rank.warps, counts);
            const unsigned ties_before = positions.exclusive & 65535u;
            unsigned pos = (positions.exclusive >> 16) + min(remaining, ties_before);
            unsigned quota = remaining > ties_before ? remaining - ties_before : 0;
            const auto column = [&](unsigned slot) {
                if (slot == KEYS_PER_THREAD) return tid;
                if (slot > KEYS_PER_THREAD) return tail;
                return head + 4 * ((slot / 4) * THREADS + tid) + slot % 4;
            };
            // This branch never uses the radix histogram. Stage the
            // selected indices there, then store them in contiguous stripes.
            while (greater) {
                const unsigned slot = __ffsll(greater) - 1;
                greater &= greater - 1;
                histogram[pos++] = column(slot) + unsigned(offset);
            }
            while (equal && quota) {
                const unsigned slot = __ffsll(equal) - 1;
                equal &= equal - 1;
                histogram[pos++] = column(slot) + unsigned(offset);
                --quota;
            }
            __syncthreads();
            for (unsigned i = tid; i < args.topk; i += THREADS)
                output[i] = Index(histogram[i]);
            return;
        }
    }


    if constexpr (Resident && Vectorized) {
        if (length <= 4u * THREADS) {
            constexpr unsigned COARSE_BINS = 2048, LIMIT = 128;
            static_assert(COARSE_BINS >= 2 * LIMIT);
            static_assert(!Resident || !Vectorized || COARSE_BINS == 8 * THREADS);
            static_assert(!Resident || !Vectorized || THREADS >= 2 * LIMIT);
            const CoarseHistogram coarse_hist{histogram};
            for (unsigned bin = tid; bin < COARSE_BINS; bin += THREADS)
                histogram[bin] = 0;
            __syncthreads();
            bool have_nan = false;
            visit_vectorized_row(input, length, head, vectors, [&](unsigned bits) {
                have_nan |= is_nan_bits(bits);
                atomicAdd(&coarse_hist[short_coarse_bin(bits)], 1u);
            });
            if (__syncthreads_or(have_nan)) {
                reject_nan();
                return;
            }
            RadixRankView coarse_rank{coarse_hist, rank.warps, rank.threshold, rank.above, rank.equal};
            select_hist<COARSE_BINS>(coarse_rank, args.topk);
            const unsigned cutoff_bin = rank.threshold, count = rank.equal;
            const unsigned above = rank.above, need = args.topk - above;
            if (count <= LIMIT) {
                // Once the histogram is finished, reuse it for exact keys and IDs.
                unsigned* const cutoff_keys = histogram;
                unsigned* const cutoff_ids = histogram + LIMIT;
                unsigned row_keys[4], greater_mask = 0, equal_mask = 0;
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned col = j * THREADS + tid;
                    if (col < length) {
                        const unsigned bits = input[col], bin = short_coarse_bin(bits);
                        row_keys[j] = key_from_bits(bits);
                        greater_mask |= unsigned(bin > cutoff_bin) << j;
                        equal_mask |= unsigned(bin == cutoff_bin) << j;
                    }
                }
                const unsigned packed = (unsigned(__popc(greater_mask)) << 16) | unsigned(__popc(equal_mask));
                const auto positions = topk_select_common::block_prefix<false>(rank.warps, packed);
                unsigned g = positions.exclusive >> 16, e = positions.exclusive & 65535u;
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned col = j * THREADS + tid;
                    if (greater_mask & (1u << j)) {
                        output[g++] = Index(col + unsigned(offset));
                    } else if (equal_mask & (1u << j)) {
                        cutoff_keys[e] = row_keys[j];
                        cutoff_ids[e++] = col;
                    }
                }
                __syncthreads();
                if (need == count) {
                    if (tid < count)
                        output[above + tid] = Index(cutoff_ids[tid] + unsigned(offset));
                } else {
                    const unsigned candidate = tid / 2;
                    const unsigned peer = tid % 2;
                    unsigned exact_rank = 0;
                    if (candidate < count) {
                        // Each adjacent pair ranks one key over disjoint halves
                        // of the same exact candidate set.
                        const unsigned key = cutoff_keys[candidate];
                        const unsigned middle = count / 2;
                        const unsigned begin = peer == 0 ? 0 : middle;
                        const unsigned end = peer == 0 ? middle : count;
                        #pragma unroll 1
                        for (unsigned j = begin; j < end; ++j) {
                            const unsigned other = cutoff_keys[j];
                            exact_rank += other > key || (other == key && j < candidate);
                        }
                    }
                    exact_rank += __shfl_xor_sync(0xffffffffu, exact_rank, 1);
                    if (peer == 0 && candidate < count && exact_rank < need)
                        output[above + exact_rank] = Index(cutoff_ids[candidate] + unsigned(offset));
                }
                return;
            }
            // An oversized bucket falls through to the four exact FP32 digits.
        }
    }

    unsigned prefix = 0, mask = 0, remaining = args.topk;
    // Count each of the four digits in order to find the exact cutoff key.
    // Only keys in the selected prefix contribute to the next digit.
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned digit = lane; digit < BINS; digit += 32)
            histogram[warp * (BINS + 1) + digit] = 0;
        __syncthreads();
        bool have_nan = loaded_nan;
        const auto count_key = [&](unsigned key) {
            if ((key & mask) == prefix) {
                const unsigned digit = (key >> shift) & 255u;
                atomicAdd(&histogram[warp * (BINS + 1) + digit], 1u);
            }
        };
        if (keep_keys) {
            #pragma unroll
            for (unsigned j = 0; j < KEYS_PER_THREAD; ++j) {
                const bool valid = Vectorized ? (j / 4) * THREADS + tid < vectors : j * THREADS + tid < length;
                if (valid) count_key(keys[j]);
            }
            if constexpr (Vectorized) {
                if (tid < head) count_key(head_key);
                if (tail < length) count_key(tail_key);
            }
        } else if constexpr (Vectorized) {
            const auto count_bits = [&](unsigned bits) {
                if (shift == 24) have_nan |= is_nan_bits(bits);
                count_key(key_from_bits(bits));
            };
            if constexpr (AggregateFirstDigit) {
                static_assert(!Resident);
                if (shift == 24) {
                    const unsigned full = vectors & ~31u;
                    const auto* middle = reinterpret_cast<const uint4*>(input + head);
                    const auto count_peer_bin = [&](unsigned bits) {
                        have_nan |= is_nan_bits(bits);
                        const unsigned bin = key_from_bits(bits) >> 24;
                        const unsigned peers = __match_any_sync(0xffffffffu, bin);
                        if (lane == unsigned(__ffs(peers) - 1))
                            atomicAdd(histogram + warp * (BINS + 1) + bin, unsigned(__popc(peers)));
                    };
                    for (unsigned v = tid; v < full; v += THREADS) {
                        const uint4 bits = middle[v];
                        count_peer_bin(bits.x);
                        count_peer_bin(bits.y);
                        count_peer_bin(bits.z);
                        count_peer_bin(bits.w);
                    }
                    if (full + tid < vectors) {
                        const uint4 bits = middle[full + tid];
                        count_bits(bits.x);
                        count_bits(bits.y);
                        count_bits(bits.z);
                        count_bits(bits.w);
                    }
                    if (tid < head) count_bits(input[tid]);
                    if (tail < length) count_bits(input[tail]);
                } else {
                    visit_vectorized_row(input, length, head, vectors, count_bits);
                }
            } else {
                visit_vectorized_row(input, length, head, vectors, count_bits);
            }
        } else {
            for (unsigned i = tid; i < length; i += THREADS) {
                const unsigned bits = input[i];
                if (shift == 24) have_nan |= is_nan_bits(bits);
                count_key(key_from_bits(bits));
            }
        }
        if (shift == 24) {
            if (__syncthreads_or(have_nan)) {
                reject_nan();
                return;
            }
        } else {
            __syncthreads();
        }
        select_warp_histogram_digit(rank, histogram, tid, remaining);
        remaining -= rank.above;
        prefix |= rank.threshold << shift;
        mask |= 255u << shift;
    }

    __shared__ unsigned written_above, written_equal;
    if (tid == 0) written_above = written_equal = 0;
    __syncthreads();
    const unsigned above = args.topk - remaining;
    if constexpr (AggregateFirstDigit) {
        const unsigned count = (length + 3) / 4;
        for (unsigned group = warp * 32; group < count; group += THREADS) {
            const unsigned col = (group + lane) * 4;
            const uint4 values = load4(input, col, length);
            const unsigned bits[4]{values.x, values.y, values.z, values.w};
            unsigned greater = 0, equal = 0;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (col + j < length) {
                    const unsigned key = key_from_bits(bits[j]);
                    greater |= unsigned(key > prefix) << j;
                    equal |= unsigned(key == prefix) << j;
                }
            }
            uint2 positions = reserve_vector(&written_above, &written_equal, greater, equal);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (greater & (1u << j))
                    output[positions.x++] = Index(col + j) + offset;
                if (equal & (1u << j)) {
                    if (positions.y < remaining)
                        output[above + positions.y] = Index(col + j) + offset;
                    ++positions.y;
                }
            }
        }
        return;
    }
    const unsigned earlier = (1u << lane) - 1;
    const unsigned rounded = (length + 31u) & ~31u;
    for (unsigned i = tid; i < rounded; i += THREADS) {
        const unsigned key = i < length ? key_from_bits(input[i]) : 0u;
        const unsigned greater = __ballot_sync(0xffffffffu, i < length && key > prefix);
        const unsigned equal = __ballot_sync(0xffffffffu, i < length && key == prefix);
        unsigned greater_start = 0, equal_start = 0;
        if (lane == 0) {
            if (greater) greater_start = atomicAdd(&written_above, unsigned(__popc(greater)));
            if (equal) equal_start = atomicAdd(&written_equal, unsigned(__popc(equal)));
        }
        greater_start = __shfl_sync(0xffffffffu, greater_start, 0);
        equal_start = __shfl_sync(0xffffffffu, equal_start, 0);
        if (i < length && key > prefix) {
            output[greater_start + __popc(greater & earlier)] = Index(i) + offset;
        } else if (i < length && key == prefix) {
            const unsigned pos = equal_start + __popc(equal & earlier);
            if (pos < remaining) output[above + pos] = Index(i) + offset;
        }
    }
}

// First ordered FP32 key that rounds to this bin or a higher one.
// The low half code of each positive bin is even. In negative bins the
// preceding code is even, so the exact midpoint belongs one bin lower.
__device__ __forceinline__ unsigned fp32_cutoff_bound(unsigned bin) {
    const unsigned ordered_half = bin << 5;
    if (ordered_half <= 0x03ffu) return 0x007fffffu; // -infinity
    if (ordered_half > 0xfc00u) return 0xff800001u;  // past +infinity
    if (ordered_half == 0x8000u) return 0x80000000u; // +0, after -0
    if (ordered_half == 0x0400u) return key_from_bits(__float_as_uint(-65520.0f)) + 1;
    if (ordered_half == 0xfc00u) return key_from_bits(__float_as_uint(65520.0f));
    const bool negative = ordered_half < 0x8000u;
    const unsigned current = ordered_half ^ (negative ? 0xffffu : 0x8000u);
    const unsigned previous = negative ? current + 1 : current - 1;
    const float low = __half2float(__ushort_as_half(previous));
    const float high = __half2float(__ushort_as_half(current));
    return key_from_bits(__float_as_uint((low + high) * 0.5f)) + unsigned(negative);
}

template<bool Filter, typename Visit>
__device__ __forceinline__ void visit_cutoff_vectors(const unsigned* input, unsigned length,
                                                     const unsigned* bitmap, Visit visit) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned vectors = (length + 3) / 4;
    for (unsigned group = warp * 32; group < vectors; group += THREADS) {
        const unsigned membership = Filter ? bitmap[group / 32] : 0xffffffffu;
        if (!membership) continue;
        const unsigned column = (group + lane) * 4;
        const bool active = column < length && (membership & (1u << lane));
        visit(active ? load4(input, column, length) : uint4{}, column, active, group / 32);
    }
}

// One CTA owns the row throughout. An ordered half bin identifies an exact
// range, and four FP32 digits resolve membership within that range.
template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void fixed_wide_cutoff_topk(TopkSelectArgs args) {
    constexpr unsigned COARSE_BINS = 2048, STRIPES = 4;
    constexpr unsigned COARSE_WORDS = COARSE_BINS * STRIPES / 2;
    constexpr unsigned DIGIT_WORDS = WARPS * (BINS + 1);
    constexpr unsigned VECTOR_GROUPS = 131072 / (4 * 32);
    __shared__ unsigned histogram[COARSE_WORDS > DIGIT_WORDS ? COARSE_WORDS : DIGIT_WORDS];
    __shared__ unsigned coarse_totals[COARSE_BINS], bitmap[VECTOR_GROUPS];
    __shared__ RadixRank rank;
    __shared__ unsigned written_above, written_equal, cutoff_lower, cutoff_upper;

    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const unsigned warp = tid / 32, lane = tid % 32;
    const int end = args.end_ptr[row];
    if (end < 0 || unsigned(end) > args.vocab_size) {
        if (tid == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    const unsigned length = end;
    const auto* input = static_cast<const unsigned*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto* output = static_cast<Index*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    const unsigned offset = args.output_idx_offset ? unsigned(args.output_idx_offset[row]) : 0u;
    const bool short_row = length <= args.topk;
    if (!short_row) {
        for (unsigned i = tid; i < COARSE_WORDS; i += THREADS) histogram[i] = 0;
        __syncthreads();
    }
    bool have_nan = false;
    visit_vectorized_row(input, length, 0, length / 4, [&](unsigned bits) {
        have_nan |= is_nan_bits(bits);
        if (!short_row) {
            const unsigned stripe = (lane + warp) & (STRIPES - 1);
            const unsigned digit = short_coarse_bin(bits);
            // Four successive vector lanes touch different stripes.
            // Including the tail, a stripe sees at most 32769 keys.
            atomicAdd(&histogram[(digit / 2) * STRIPES + stripe], 1u << ((digit % 2) * 16));
        }
    });
    if (__syncthreads_or(have_nan)) {
        if (tid == 0) {
            if (args.abort_when_nan_found) assert(false && "DeepSelect PPU: NaN found");
            else output[0] = 0x3f3f3f3f;
        }
        return;
    }
    if (short_row) {
        write_short_indices<Index, THREADS>(output, args.topk, length, offset, args.idx_oob_fill_value);
        return;
    }

    RadixRankView coarse_rank{CoarseHistogram{coarse_totals}, rank.warps, rank.threshold, rank.above, rank.equal};
    const unsigned stripe = tid % STRIPES;
    for (unsigned digit = tid / STRIPES; digit < COARSE_BINS; digit += THREADS / STRIPES) {
        const unsigned packed = histogram[(digit / 2) * STRIPES + stripe];
        unsigned count = (packed >> ((digit % 2) * 16)) & 0xffffu;
        for (unsigned d = STRIPES / 2; d; d /= 2)
            count += __shfl_xor_sync(0xffffffffu, count, d);
        if (stripe == 0) coarse_rank.hist[digit] = count;
    }
    __syncthreads();
    select_hist<COARSE_BINS>(coarse_rank, args.topk);
    const unsigned cutoff_bin = rank.threshold;
    unsigned remaining = args.topk - rank.above;

    auto clear_digit = [&] {
        for (unsigned digit = lane; digit < BINS; digit += 32)
            histogram[warp * (BINS + 1) + digit] = 0;
        __syncthreads();
    };
    auto select_digit = [&] {
        __syncthreads();
        select_warp_histogram_digit(rank, histogram, tid, remaining);
        remaining -= rank.above;
        return rank.threshold;
    };
    // Reuse the coarse histogram after every warp has read the cutoff.
    if (tid == 0) {
        written_above = written_equal = 0;
        cutoff_lower = fp32_cutoff_bound(cutoff_bin);
        cutoff_upper = fp32_cutoff_bound(cutoff_bin + 1);
    }
    __syncthreads();
    const unsigned lower = cutoff_lower, upper = cutoff_upper;
    clear_digit();
    visit_cutoff_vectors<false>(input, length, bitmap, [&](uint4 bits, unsigned col, bool active, unsigned group) {
        const unsigned words[4] = {bits.x, bits.y, bits.z, bits.w};
        unsigned greater = 0;
        bool on_boundary = false;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (!active || col + j >= length) continue;
            const unsigned key = key_from_bits(words[j]);
            greater |= unsigned(key >= upper) << j;
            if (key >= lower && key < upper) {
                on_boundary = true;
                const unsigned digit = key >> 24;
                atomicAdd(&histogram[warp * (BINS + 1) + digit], 1u);
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, on_boundary);
        if (lane == 0) bitmap[group] = mask;
        if (__any_sync(0xffffffffu, greater != 0)) {
            unsigned slot = reserve_vector(&written_above, &written_equal, greater, 0).x;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if (greater & (1u << j)) output[slot++] = Index(col + j + offset);
        }
    });
    unsigned prefix = select_digit() << 24, prefix_mask = 0xff000000u;
    #pragma unroll 1
    for (int shift = 16; shift >= 0; shift -= 8) {
        clear_digit();
        visit_cutoff_vectors<true>(input, length, bitmap, [&](uint4 bits, unsigned col, bool active, unsigned) {
            const unsigned words[4] = {bits.x, bits.y, bits.z, bits.w};
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned key = key_from_bits(words[j]);
                if (active && col + j < length && (key & prefix_mask) == prefix &&
                    key >= lower && key < upper) {
                    const unsigned digit = (key >> shift) & 255u;
                    atomicAdd(&histogram[warp * (BINS + 1) + digit], 1u);
                }
            }
        });
        prefix |= select_digit() << shift;
        prefix_mask |= 255u << shift;
    }
    const unsigned above = args.topk - remaining;
    visit_cutoff_vectors<true>(input, length, bitmap, [&](uint4 bits, unsigned col, bool active, unsigned) {
        const unsigned words[4] = {bits.x, bits.y, bits.z, bits.w};
        unsigned greater = 0, equal = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (!active || col + j >= length) continue;
            const unsigned key = key_from_bits(words[j]);
            if (key < lower || key >= upper) continue;
            greater |= unsigned(key > prefix) << j;
            equal |= unsigned(key == prefix) << j;
        }
        uint2 slots = reserve_vector(&written_above, &written_equal, greater, equal);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (greater & (1u << j)) output[slots.x++] = Index(col + j + offset);
            if (equal & (1u << j)) {
                if (slots.y < remaining) output[above + slots.y] = Index(col + j + offset);
                ++slots.y;
            }
        }
    });
}

template<typename Index, bool FP>
__device__ __forceinline__ void collect_exact(TopkSelectArgs a, Shared& s, const unsigned* x, Index* out, unsigned len, uint2 bounds, bool buffered, int offset) {
    unsigned t = threadIdx.x;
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
            if constexpr (!FP) keys[j] = key_from_bits(vals[j]);
            gm |= unsigned((FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned((FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? key_from_bits(vals[j]) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
    if (base < len) {
        unsigned start = base + t * 4;
        uint4 v = load4(x, start, len);
        unsigned vals[4] = {v.x, v.y, v.z, v.w};
        unsigned gm = 0, em = 0, keys[4];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if constexpr (!FP) keys[j] = key_from_bits(vals[j]);
            gm |= unsigned(start + j < len && (FP ? __uint_as_float(vals[j]) >= high : keys[j] >= bounds.y)) << j;
            em |= unsigned(start + j < len && (FP ? (__uint_as_float(vals[j]) >= low && __uint_as_float(vals[j]) < high) : (keys[j] >= bounds.x && keys[j] < bounds.y)) && buffered) << j;
        }
        uint2 pos = reserve_vector(&s.write, &s.count, gm, em);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if ((gm >> j) & 1) out[pos.x++] = Index(start + j) + offset;
            if ((em >> j) & 1) { s.keys[pos.y] = FP ? key_from_bits(vals[j]) : keys[j]; s.indices[pos.y++] = start + j; }
        }
    }
}

template<typename Index, bool WHOLE>
__device__ __forceinline__ void finish_small_rank_bucket(Index* out, int offset, Shared& s,
                                                       unsigned above, unsigned ties, unsigned remaining) {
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

// All lanes have a valid vector in the main scan. Reserve one
// shared histogram update for lanes contributing to the same coarse bin.
__device__ __forceinline__ void count_coarse_vector(Histogram& hist, unsigned bits, bool aggregate) {
    const unsigned bin = coarse(bits);
    if (aggregate) {
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if ((threadIdx.x & 31) == unsigned(__ffs(peers) - 1))
            atomicAdd(&hist[bin], unsigned(__popc(peers)));
    } else {
        atomicAdd(&hist[bin], 1u);
    }
}

template<typename Index>
__device__ void exact_body(TopkSelectArgs a, Shared& s) {
    unsigned t = threadIdx.x, row = blockIdx.x;
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size) {
        if (t == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
        return;
    }
    unsigned len = end;
    auto x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    if (t == 0) s.nan = s.write = s.count = s.eqwrite = 0;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    __syncthreads();

    unsigned maximum_magnitude = 0;
    unsigned full = len / (THREADS * 4) * (THREADS * 4);
    if (len > a.topk) {
        for (unsigned base = 0; base < full; base += THREADS * 4) {
            unsigned i = base + t * 4;
            uint4 v = (reinterpret_cast<uintptr_t>(x) & 15) == 0
                ? *reinterpret_cast<const uint4*>(x + i) : uint4{x[i], x[i+1], x[i+2], x[i+3]};
            unsigned magnitude = max(max(v.x & 0x7fffffffu, v.y & 0x7fffffffu), max(v.z & 0x7fffffffu, v.w & 0x7fffffffu));
            maximum_magnitude = max(maximum_magnitude, magnitude);
            // NaNs map to a valid saturated bin; the whole row is rejected
            // after this scan, so the hot histogram path needs no NaN branch.
            // Long rows expose enough updates for shared-bin contention to
            // dominate, while smaller inputs retain the original scan.
            const bool aggregate = len >= 32768u;
            count_coarse_vector(s.hist, v.x, aggregate);
            count_coarse_vector(s.hist, v.y, aggregate);
            count_coarse_vector(s.hist, v.z, aggregate);
            count_coarse_vector(s.hist, v.w, aggregate);
        }
        for (unsigned i = full + t; i < len; i += THREADS) {
            unsigned bits = x[i]; maximum_magnitude = max(maximum_magnitude, bits & 0x7fffffffu);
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
    select_hist<BINS>(s, a.topk);
    unsigned bin = s.threshold, remaining = a.topk - s.above, ties = s.equal;
    uint2 bounds = coarse_bounds(bin);
    bool buffered = ties <= CAP;

    // Integer boundaries handle signed-zero and saturated extreme bins.
    if (bin != 0 && bin != 127 && bin != 128 && bin != 255)
        collect_exact<Index, true>(a, s, x, out, len, bounds, buffered, offset);
    else collect_exact<Index, false>(a, s, x, out, len, bounds, buffered, offset);

    __syncthreads();
    if (buffered && ties == remaining) {
        finish_small_rank_bucket<Index, true>(out, offset, s, s.above, ties, remaining);
        return;
    }
    if (buffered && ties <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, s.above, ties, remaining);
        return;
    }
    unsigned prefix = 0, mask = 0;
    unsigned rk[CAP / THREADS], ri[CAP / THREADS];
    int first_shift = 24;
    if (buffered) {
        unsigned lo = 0xffffffffu, hi = 0;
        #pragma unroll
        for (unsigned j = 0; j < CAP / THREADS; ++j) {
            unsigned pos = t + j * THREADS;
            rk[j] = pos < ties ? s.keys[pos] : 0;
            ri[j] = pos < ties ? s.indices[pos] : 0;
            if (pos < ties) { lo = min(lo, rk[j]); hi = max(hi, rk[j]); }
        }
        lo = __reduce_min_sync(0xffffffffu, lo); hi = __reduce_max_sync(0xffffffffu, hi);
        if ((t & 31) == 0) { s.minimum[t >> 5] = lo; s.warps[t >> 5] = hi; }
        __syncthreads();
        if (t < 32) {
            lo = __reduce_min_sync(0xffffffffu, t < WARPS ? s.minimum[t] : 0xffffffffu);
            hi = __reduce_max_sync(0xffffffffu, t < WARPS ? s.warps[t] : 0);
            if (t == 0) { s.threshold = lo; s.count = hi; }
        }
        __syncthreads();
        unsigned diff = s.threshold ^ s.count;
        first_shift = diff ? ((31 - __clz(diff)) & ~7) : -8;
        mask = first_shift == 24 ? 0 : first_shift < 0 ? 0xffffffffu : 0xffffffffu << (first_shift + 8);
        prefix = s.threshold & mask;
    }
    // Mode 1 exact refinement. No candidate truncation, including constant,
    // subnormal, infinity, and >CAP items within one coarse bin.
    bool accept_bucket = false;
    for (int shift = first_shift; shift >= 0; shift -= 8) {
        for (unsigned b = t; b < 256; b += THREADS) s.hist[b] = 0;
        __syncthreads();
        for (unsigned j = t; j < (buffered ? ties : len); j += THREADS) {
            unsigned bits = buffered ? 0 : x[j];
            unsigned key = buffered ? rk[j / THREADS] : key_from_bits(bits);
            bool valid = buffered || coarse(bits) == bin;
            if (valid && (key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        select_hist<256>(s, remaining);
        remaining -= s.above;
        prefix |= s.threshold << shift;
        mask |= 255u << shift;
        if (remaining == s.equal) { accept_bucket = true; break; }
        __syncthreads();
    }
    for (unsigned j = t; j < (buffered ? ties : len); j += THREADS) {
        unsigned bits = buffered ? 0 : x[j];
        unsigned key = buffered ? rk[j / THREADS] : key_from_bits(bits);
        unsigned index = buffered ? ri[j / THREADS] : j;
        if (buffered || coarse(bits) == bin) {
            if (key > prefix || (accept_bucket && key == prefix)) {
                unsigned pos = atomicAdd(&s.write, 1u);
                out[pos] = Index(index) + offset;
            } else if (!accept_bucket && key == prefix) {
                unsigned pos = atomicAdd(&s.eqwrite, 1u);
                if (pos < remaining) out[a.topk - remaining + pos] = Index(index) + offset;
            }
        }
    }
}
template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void exact_topk(TopkSelectArgs a) {
    __shared__ Shared s;
    exact_body<Index>(a, s);
}

// Classify rows on device: the tensor width is not each row's valid length.
template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void exact_short_subset(TopkSelectArgs a) {
    int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (end > 16384) return;
    __shared__ Shared s;
    exact_body<Index>(a, s);
}

constexpr unsigned SAMPLE_CAP = SGLANG_SAMPLE_CAPACITY;

__device__ unsigned* sample_meta(TopkSelectArgs a, unsigned row) {
    return static_cast<unsigned*>(a.ppu_workspace) + uint64_t(row) * SGLANG_WORKSPACE_WORDS;
}
// The first coarse digit saturates negative and positive extremes. Refine only
// those two bins, using the original sample registers and rank.
template<unsigned ITEMS>
__device__ __forceinline__ unsigned refine_saturated_sample(
    Shared& s, const unsigned (&raw)[ITEMS], unsigned samples, unsigned wanted_bin, unsigned rank, int last_shift
) {
    const unsigned t = threadIdx.x, lane = t & 31;
    unsigned keys[ITEMS];
    bool present[ITEMS];
    #pragma unroll
    for (unsigned i = 0; i < ITEMS; ++i) {
        present[i] = t + i * THREADS < samples && coarse(raw[i]) == wanted_bin;
        keys[i] = key_from_bits(raw[i]);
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
        select_hist<BINS>(s, rank);
        rank -= s.above;
        prefix |= s.threshold << shift;
        mask |= 255u << shift;
        const bool unique = s.equal == 1;
        __syncthreads();
        if (unique) {
            #pragma unroll
            for (unsigned i = 0; i < ITEMS; ++i) {
                if (present[i] && (keys[i] & mask) == prefix) s.hist[0] = keys[i];
            }
            __syncthreads();
            return s.hist[0];
        }
    }
    // The lower edge is sufficient for candidate certification. Clamp
    // the lower edge of the negative extreme so a rounded key stays numeric.
    return last_shift ? max(0x007fffffu, prefix) : prefix;
}

template<bool RETRY = false>
__device__ __forceinline__ void sample_pivot_body(TopkSelectArgs a, Shared& s, bool overflow_retry) {
    unsigned t = threadIdx.x, row = blockIdx.x;
    auto meta = sample_meta(a, row);
    if (t == 0) { meta[0] = meta[1] = meta[2] = meta[3] = meta[4] = 0; s.nan = 0; }
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk) return;
    unsigned len = end, samples = min(len, len >= 262144 ? 8192u : len >= 131072 ? 4096u : len >= 65536 ? 1024u : 512u);
    // A split scan spans several CUs. Increase sample coverage when its
    // expected upper tail contains only a few dozen observations.
    if (a.ppu_split_count > 1 && len >= 65536) {
        const unsigned power = 32u - __clz(len - 1u);
        samples = max(samples, min(16384u, 1u << (power - 5u)));
    }
    const bool spread = RETRY && a.topk == 2048 && a.ppu_split_count == 1 &&
                        a.batch_size <= 256 && samples <= 1024 && len >= 16384;
    if (spread) samples = 2048;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    __syncthreads();
    auto x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    unsigned invalid = 0;
    constexpr unsigned ITEMS = 16384u / THREADS;
    unsigned raw[ITEMS];
    #pragma unroll
    for (unsigned i = 0; i < ITEMS; ++i) {
        const unsigned j = t + i * THREADS;
        raw[i] = 0;
        if (j >= samples) continue;
        const uint64_t position = spread ?
            ((uint64_t(j >> 2) * len / (samples >> 2)) & ~3ull) + (j & 3) :
            uint64_t(j >> 5) * len / (samples >> 5) + (j & 31);
        const unsigned bits = x[position];
        raw[i] = bits;
        if (is_nan_bits(bits)) invalid = 1;
        else atomicAdd(&s.hist[coarse(bits)], 1u);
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
        // When sampling density is below one in 32, reserve a larger margin
        // only if the widened rank stays within the ordinary histogram bins.
        if (saturated || len > 32u * samples) {
            const unsigned widened_scale = saturated && len < 65536 ? 20u : (!RETRY && saturated && a.batch_size >= 8 ? 14u : 13u);
            const unsigned tail_wide = unsigned((uint64_t(a.topk) * samples * widened_scale + denominator - 1) / denominator);
            const unsigned widened = min(samples, tail_wide + guard);
            if (saturated || (widened > s.hist[255] && widened <= samples - s.hist[0])) rank = widened;
            if (!saturated) {
                const unsigned tail_extra = unsigned((uint64_t(a.topk) * samples * (!RETRY && a.batch_size >= 8 ? 18u : 16u) + denominator - 1) / denominator);
                wider_rank = min(samples, tail_extra + guard);
                if (wider_rank <= s.hist[255] || wider_rank > samples - s.hist[0]) wider_rank = 0;
            }
        }
    }
    select_hist<BINS>(s, rank);
    // A dense sample neighbourhood can hide a much larger full-row candidate list.
    if (wider_rank) {
        const unsigned initial_bin = s.threshold;
        unsigned nearby = s.above;
        #pragma unroll
        for (unsigned d = 0; d < 8; ++d)
            if (d <= initial_bin) nearby += s.hist[initial_bin - d];
        if (nearby < wider_rank) {
            rank = wider_rank;
            select_hist<BINS>(s, rank);
        }
    }
    const unsigned selected_bin = s.threshold;
    const unsigned rank_in_bin = rank - s.above;
    unsigned lower = coarse_bounds(selected_bin).x;
    if (selected_bin == 0 || selected_bin == 255) {
        __syncthreads();
        const int last_shift = a.ppu_split_count > 1 ? 16 : 0;
        lower = refine_saturated_sample(s, raw, samples, selected_bin, rank_in_bin, last_shift);
    }
    if (t == 0) meta[0] = lower;
}
__global__ void sample_pivot(TopkSelectArgs a) {
    __shared__ Shared s;
    sample_pivot_body(a,s,false);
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
template<bool LOCAL, bool PAIRED_LOADS = false>
__device__ __forceinline__ void sample_collect_body(TopkSelectArgs a) {
    __shared__ unsigned counters[2];
    unsigned row = blockIdx.x, part = blockIdx.y, t = threadIdx.x;
    if constexpr (LOCAL) { if (t == 0) counters[0] = counters[1] = 0; __syncthreads(); }
    auto meta = sample_meta(a, row);
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk) return;
    unsigned len = end, lower = meta[0], maximum_magnitude = 0;
    float low = __uint_as_float(lower & 0x80000000u ? lower ^ 0x80000000u : ~lower);
    auto x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    unsigned full = len / (THREADS * 4) * (THREADS * 4);
    unsigned base = part * THREADS * 4;
    const unsigned step = a.ppu_split_count * THREADS * 4;
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    const auto collect = [&](uint4 v, unsigned first) {
        unsigned vals[4] = {v.x, v.y, v.z, v.w}, em = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            maximum_magnitude = max(maximum_magnitude, vals[j] & 0x7fffffffu);
            em |= unsigned(__uint_as_float(vals[j]) >= low) << j;
        }
        uint4 pos = reserve_sample(LOCAL ? counters + 1 : meta + 1, em);
        unsigned positions[4] = {pos.x,pos.y,pos.z,pos.w};
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if ((em >> j) & 1) {
            unsigned dst = positions[j];
            if (dst < SAMPLE_CAP) { reinterpret_cast<uint2*>(meta + 8)[dst] = uint2{key_from_bits(vals[j]), first + j}; }
        }
    };
    if constexpr (PAIRED_LOADS) {
        static_assert(LOCAL);
        if (aligned) {
            for (; base + step < full; base += 2 * step) {
                const unsigned first = base + t * 4, second = first + step;
                uint4 first_words{}, second_words{};
                // Issue both vectors before consuming either load result.
                asm volatile(
                    "ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
                    "ppu.ld.global.v4.u32 {%4, %5, %6, %7}, [%9];"
                    : "+r"(first_words.x), "+r"(first_words.y), "+r"(first_words.z), "+r"(first_words.w),
                      "+r"(second_words.x), "+r"(second_words.y), "+r"(second_words.z), "+r"(second_words.w)
                    : "l"(x + first), "l"(x + second)
                    : "memory");
                collect(first_words, first);
                collect(second_words, second);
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
            em |= unsigned(first + j < len && __uint_as_float(vals[j]) >= low) << j;
        }
        uint4 pos = reserve_sample(LOCAL ? counters + 1 : meta + 1, em);
        unsigned positions[4] = {pos.x,pos.y,pos.z,pos.w};
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) if ((em >> j) & 1) {
            unsigned dst = positions[j];
            if (dst < SAMPLE_CAP) { reinterpret_cast<uint2*>(meta + 8)[dst] = uint2{key_from_bits(vals[j]), first + j}; }
        }
    }
    if (__any_sync(0xffffffffu, maximum_magnitude > 0x7f800000u) && (t & 31) == 0) atomicOr(meta + 2, 1u);
    if constexpr (LOCAL) { __syncthreads(); if (t == 0) meta[1] = counters[1]; }
}

template<typename Index, unsigned items>
__device__ void finish_rank_bucket(TopkSelectArgs a, Shared& s, unsigned row, unsigned above,
                                   unsigned ties, unsigned remain, unsigned greater, unsigned equal,
                                   const unsigned (&keys)[items], const unsigned (&ids)[items]);

template<typename Index, unsigned LIMIT, bool STAGED = false, bool PARTITIONED = false, bool INDEX_ONLY = false>
__device__ void sample_select_direct(TopkSelectArgs a, Shared& s, unsigned count,
                          const uint2* pairs, const unsigned* ends = nullptr, unsigned row = blockIdx.x) {
    unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
    auto out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    unsigned keys[LIMIT / THREADS], indices[LIMIT / THREADS];
    unsigned lo=0xffffffffu, hi=0;
    unsigned part=0;
    uint3 boundaries{0,0,0};
    const bool few=PARTITIONED && a.ppu_split_count<=4;
    if constexpr(PARTITIONED) {
        if(few) boundaries=uint3{ends[0],ends[1],ends[2]};
    }
    #pragma unroll
    for (unsigned j=0;j<LIMIT/THREADS;++j) {
        unsigned p=t+j*THREADS;
        uint2 entry{0,0};
        if (p<count) {
            if constexpr (INDEX_ONLY) {
                const unsigned idx = reinterpret_cast<const unsigned*>(pairs)[p];
                const auto* x = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
                entry = uint2{key_from_bits(x[idx]), idx};
            } else if constexpr (PARTITIONED) {
                // Per-lane ranks increase. Skip empty parts and cross each boundary once.
                unsigned start=0;
                if(few) {
                    part=unsigned(p>=boundaries.x)+unsigned(p>=boundaries.y)+unsigned(p>=boundaries.z);
                    start=p>=boundaries.z ? boundaries.z : p>=boundaries.y ? boundaries.y :
                          p>=boundaries.x ? boundaries.x : 0;
                } else {
                    while(p>=ends[part]) ++part;
                    start=part ? ends[part-1] : 0;
                }
                entry=pairs[part*(SGLANG_PART_WORDS/2) + p-start];
            } else if constexpr (STAGED) {
                entry=uint2{s.keys[p],s.indices[p]};
            } else {
                entry=pairs[p];
            }
        }
        keys[j]=entry.x;indices[j]=entry.y;
        if(p<count){lo=min(lo,entry.x);hi=max(hi,entry.x);}
    }
    lo=__reduce_min_sync(0xffffffffu,lo);hi=__reduce_max_sync(0xffffffffu,hi);
    if(lane==0){s.minimum[warp]=lo;s.warps[warp]=hi;}
    __syncthreads();
    lo=__reduce_min_sync(0xffffffffu,lane<WARPS?s.minimum[lane]:0xffffffffu);
    hi=__reduce_max_sync(0xffffffffu,lane<WARPS?s.warps[lane]:0);
    unsigned diff=lo^hi;
    int first_shift=diff?((31-__clz(diff))&~7):-8;
    unsigned mask=first_shift==24?0:first_shift<0?0xffffffffu:0xffffffffu<<(first_shift+8);
    unsigned prefix=lo&mask,remain=a.topk;
    if constexpr (PARTITIONED) {
        // Subtracting a common unsigned minimum preserves all ranks and ties.
        // Align the first radix digit to the observed range between min and max.
        const unsigned span=hi-lo;
        first_shift=span ? max(0, 24-__clz(span)) : -8;
        mask=prefix=0;
        #pragma unroll
        for(unsigned j=0;j<LIMIT/THREADS;++j)keys[j]-=lo;
    }
    bool accept_bucket=false;
    for(int shift=first_shift;shift>=0 && !accept_bucket;){
        for(unsigned b=t;b<256;b+=THREADS)s.hist[b]=0;
        __syncthreads();
        #pragma unroll
        for(unsigned j=0;j<LIMIT/THREADS;++j){
            unsigned key=keys[j];bool valid=t+j*THREADS<count && (key&mask)==prefix;
            unsigned bin=(key>>shift)&255;
            if(shift==first_shift){
                unsigned peers=__match_any_sync(0xffffffffu,valid?bin:256u);
                if(valid && lane==unsigned(__ffs(peers)-1))atomicAdd(&s.hist[bin],unsigned(__popc(peers)));
            } else if(valid) atomicAdd(&s.hist[bin],1u);
        }
        __syncthreads();select_hist<256>(s,remain);
        if constexpr (PARTITIONED) {
            if (shift==first_shift && s.equal<=64) {
                const unsigned edge=s.threshold, above=s.above, ties=s.equal;
                unsigned greater=0, equal=0;
                #pragma unroll
                for(unsigned j=0;j<LIMIT/THREADS;++j) {
                    const bool valid=t+j*THREADS<count;
                    const unsigned bin=keys[j]>>shift;
                    greater|=unsigned(valid && bin>edge)<<j;
                    equal|=unsigned(valid && bin==edge)<<j;
                }
                finish_rank_bucket<Index,LIMIT/THREADS>(a,s,row,above,ties,remain-above,
                                                        greater,equal,keys,indices);
                return;
            }
        }
        remain-=s.above;prefix|=s.threshold<<shift;mask|=255u<<shift;
        accept_bucket=remain==s.equal;__syncthreads();
        if (shift==0) break;
        shift=max(0,shift-8);
    }
    uint64_t greater = 0, equal = 0;
    #pragma unroll
    for (unsigned j = 0; j < LIMIT / THREADS; ++j) {
        bool valid = t + j * THREADS < count;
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
        if (keep) out[pos++] = Index(indices[j]) + offset;
    }
}

template<typename Index, bool PARTITIONED>
__device__ __forceinline__ void finish_certified_candidates(TopkSelectArgs a, Shared& s, unsigned count,
                                                         bool invalid, const uint2* pairs,
                                                         const unsigned* ends = nullptr) {
    constexpr unsigned capacity = PARTITIONED ? 4096u : SAMPLE_CAP;
    if (invalid || !candidate_count_valid(count, a.topk, capacity)) {
        if constexpr (PARTITIONED) __syncthreads();
        exact_body<Index>(a, s);
        return;
    }
    if constexpr (PARTITIONED) {
        if (count <= 1024) sample_select_direct<Index, 1024, false, true>(a, s, count, pairs, ends);
        else if (count <= 2048) sample_select_direct<Index, 2048, false, true>(a, s, count, pairs, ends);
        else sample_select_direct<Index, 4096, false, true>(a, s, count, pairs, ends);
    } else {
        if (count <= 4096) sample_select_direct<Index, 4096>(a, s, count, pairs);
        else if (a.ppu_split_count > 1 && count <= 5120)
            sample_select_direct<Index, 5120>(a, s, count, pairs);
        else sample_select_direct<Index, 8192>(a, s, count, pairs);
    }
}

template<typename Index>
__device__ __forceinline__ void sample_finish_body(TopkSelectArgs a, Shared& s) {
    unsigned t = threadIdx.x, row = blockIdx.x;
    auto meta = sample_meta(a, row);
    int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    unsigned count = meta[1];
    const bool invalid = end < 0 || unsigned(end) > a.vocab_size || unsigned(end) <= a.topk || meta[2];
    finish_certified_candidates<Index, false>(a, s, count, invalid, reinterpret_cast<const uint2*>(meta + 8));
}

template<typename Index, bool FILTER_SHORT = false, bool PAIRED_LOADS = false>
__global__ __launch_bounds__(THREADS, 1) void sample_collect_finish(TopkSelectArgs a) {
    if constexpr (FILTER_SHORT) {
        int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
        if (end >= 0 && end <= 16384) return;
    }
    __shared__ Shared s;
    sample_pivot_body(a,s,false);
    __syncthreads();
    sample_collect_body<true, PAIRED_LOADS>(a);
    // Each row has one producer CTA. Publish all of its global writes before
    // any of the same CTA's lanes start reading the candidate list.
    __syncthreads();
    const int length = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    const unsigned* meta = sample_meta(a, blockIdx.x);
    const bool overflow_retry = a.topk == 2048 && a.ppu_split_count == 1 && a.batch_size <= 256 &&
                                length >= 16384 && length < 131072 && meta[1] > 8192u;
    if (length >= 16384 && unsigned(length) <= a.vocab_size && unsigned(length) > a.topk &&
        (meta[1] < a.topk || overflow_retry) && !meta[2]) {
        // Finish every lane's metadata reads before resetting its row counters.
        __syncthreads();
        sample_pivot_body<true>(a, s, overflow_retry);
        __syncthreads();
        sample_collect_body<true, PAIRED_LOADS>(a);
        __syncthreads();
    }
    sample_finish_body<Index>(a, s);
}

__device__ __forceinline__ float estimate_tail_z(unsigned length,unsigned k,float target_factor=1.45f) {
    const float probability=fminf(.49f,target_factor*float(k)/float(length));
    const float t=sqrtf(-2.f*logf(probability));
    return t-(2.515517f+t*(.802853f+t*.010328f))/(1.f+t*(1.432788f+t*(.189269f+t*.001308f)));
}

template<typename Index, unsigned items>
__device__ void finish_rank_bucket(TopkSelectArgs a, Shared& s, unsigned row, unsigned above,
                                   unsigned ties, unsigned remain, unsigned greater, unsigned equal,
                                   const unsigned (&keys)[items], const unsigned (&ids)[items]) {
    const unsigned t=threadIdx.x, lane=t&31, warp=t/32;
    const int offset=a.output_idx_offset ? a.output_idx_offset[row] : 0;
    auto* out=static_cast<Index*>(a.output_index)+uint64_t(row)*a.stride_output_index_batch;
    const unsigned packed=(__popc(greater)<<16)+__popc(equal);
    unsigned inclusive=packed;
    #pragma unroll
    for(unsigned delta=1;delta<32;delta*=2){
        unsigned other=__shfl_up_sync(0xffffffffu,inclusive,delta);
        if(lane>=delta)inclusive+=other;
    }
    if(lane==31)s.hist[warp]=inclusive;
    __syncthreads();
    unsigned warp_sum=lane<WARPS?s.hist[lane]:0;
    unsigned before=__reduce_add_sync(0xffffffffu,lane<warp?warp_sum:0u)+inclusive-packed;
    unsigned out_pos=before>>16, edge_pos=before&0xffffu;
    #pragma unroll
    for(unsigned j=0;j<items;++j){
        if((greater>>j)&1u)out[out_pos++]=Index(ids[j])+offset;
        if((equal>>j)&1u){
            s.keys[edge_pos]=keys[j];
            s.indices[edge_pos++]=ids[j];
        }
    }
    __syncthreads();
    if (ties == remain) {
        finish_small_rank_bucket<Index, true>(out, offset, s, above, ties, remain);
    } else if (ties <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, above, ties, remain);
    } else {
        a.output_index=static_cast<Index*>(a.output_index)+above;a.topk=remain;
        sample_select_direct<Index,CAP,true>(a,s,ties,nullptr,nullptr,row);
    }
}

// Compress a full row into per-warp masks. The scan issues no shared atomics.
// Certify the candidate count, then locate the exact bucket in their compact key range.
template<typename Index, bool EXTENDED = false>
__device__ void refine_compact_range(TopkSelectArgs a, Shared& s, unsigned total, unsigned in_warp, unsigned before_warp,
                                     const unsigned* extra_keys=nullptr, const unsigned* extra_ids=nullptr, unsigned row=blockIdx.x) {
    constexpr unsigned items = CAP / THREADS + unsigned(EXTENDED);
    unsigned t=threadIdx.x,lane=t&31,warp=t/32;
    int offset=a.output_idx_offset ? a.output_idx_offset[row] : 0;
    auto* out=static_cast<Index*>(a.output_index)+uint64_t(row)*a.stride_output_index_batch;
    unsigned keys[items],ids[items],low=0xffffffffu,high=0;
    #pragma unroll
    for(unsigned j=0;j<items;++j){
        unsigned slot = j * 32 + lane;
        unsigned i = warp * (CAP / WARPS) + slot;
        keys[j]=ids[j]=0;
        if (slot<in_warp) {
            if constexpr (EXTENDED) {
                if (j==CAP/THREADS) {
                    keys[j]=extra_keys[warp*32+lane];
                    ids[j]=extra_ids[warp*32+lane];
                } else {
                    keys[j]=s.keys[i];ids[j]=s.indices[i];
                }
            } else {
                keys[j]=s.keys[i];ids[j]=s.indices[i];
            }
        }
        if(slot<in_warp){low=min(low,keys[j]);high=max(high,keys[j]);}
    }
    low=__reduce_min_sync(0xffffffffu,low);high=__reduce_max_sync(0xffffffffu,high);
    if(!lane){s.minimum[warp]=low;s.warps[warp]=high;}
    __syncthreads();
    low=__reduce_min_sync(0xffffffffu,lane<WARPS?s.minimum[lane]:0xffffffffu);
    high=__reduce_max_sync(0xffffffffu,lane<WARPS?s.warps[lane]:0u);
    if (high == low || total == a.topk) {
        for (unsigned slot = lane; slot < in_warp && before_warp + slot < a.topk; slot += 32)
            out[before_warp + slot] = Index(ids[slot/32]) + offset;
        return;
    }
    unsigned bits=32u-__clz(high-low),shift=bits>8?bits-8:0;
    for(unsigned b=t;b<256;b+=THREADS)s.hist[b]=0;
    if(!t)s.write=s.count=0;
    __syncthreads();
    #pragma unroll
    for(unsigned j=0;j<items;++j)if(j*32+lane<in_warp)atomicAdd(&s.hist[(keys[j]-low)>>shift],1u);
    __syncthreads();
    select_hist<256>(s,a.topk);
    unsigned threshold=s.threshold,above=s.above,ties=s.equal,remain=a.topk-above;
    __syncthreads();
    // Each lane reserves its greater and boundary hits together. The two
    // 16-bit populations each fit in the verified on-chip capacity.
    unsigned greater=0, equal=0;
    #pragma unroll
    for(unsigned j=0;j<items;++j){
        const bool valid=j*32+lane<in_warp;
        const unsigned bin=(keys[j]-low)>>shift;
        greater|=unsigned(valid && bin>threshold)<<j;
        equal|=unsigned(valid && bin==threshold)<<j;
    }
    finish_rank_bucket<Index,items>(a,s,row,above,ties,remain,greater,equal,keys,ids);
}
// Retry only a warp whose fixed staging slice filled, after the CTA has
// certified that every threshold survivor fits in the total candidate buffer.
template<typename Index>
__device__ void repair_compact_candidates(TopkSelectArgs a, Shared& s, const unsigned* scores,
                                         unsigned length, const unsigned* survivors, unsigned count,
                                         const unsigned* extra_keys, const unsigned* extra_ids,
                                         float pivot, bool nonfinite) {
    constexpr unsigned slots = CAP / WARPS;
    constexpr unsigned capacity = slots + 32;
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x / 32;
    const unsigned n = lane < WARPS ? survivors[lane] : 0;
    const unsigned total = __reduce_add_sync(0xffffffffu, n);
    if (!candidate_count_valid(total, a.topk, CAP) || __syncthreads_or(nonfinite)) {
        exact_body<Index>(a, s);
        return;
    }

    const unsigned leading = __reduce_add_sync(0xffffffffu, lane < warp ? n : 0);
    unsigned keys[capacity / 32], ids[capacity / 32];
    if (count <= capacity) {
        #pragma unroll
        for (unsigned i = 0; i < capacity / 32; ++i) {
            const unsigned position = 32 * i + lane;
            if (position < count) {
                keys[i] = position < slots ? s.keys[warp * slots + position] : extra_keys[warp * 32 + lane];
                ids[i] = position < slots ? s.indices[warp * slots + position] : extra_ids[warp * 32 + lane];
            }
        }
    }
    __syncthreads();
    if (count <= capacity) {
        #pragma unroll
        for (unsigned i = 0; i < capacity / 32; ++i) {
            const unsigned position = 32 * i + lane;
            if (position < count) {
                s.keys[leading + position] = keys[i];
                s.indices[leading + position] = ids[i];
            }
        }
    } else {
        const unsigned lane_mask = (1u << lane) - 1;
        unsigned write = leading;
        const unsigned tiles = (length + 127) / 128;
        for (unsigned tile = warp; tile < tiles; tile += WARPS) {
            const unsigned col = tile * 128 + lane * 4;
            const uint4 raw = load4(scores, col, length);
            const unsigned bits[] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const bool keep = col + j < length && __uint_as_float(bits[j]) >= pivot;
                const unsigned hits = __ballot_sync(0xffffffffu, keep);
                if (keep) {
                    const unsigned position = write + __popc(hits & lane_mask);
                    s.keys[position] = key_from_bits(bits[j]);
                    s.indices[position] = col + j;
                }
                write += __popc(hits);
            }
        }
    }
    __syncthreads();
    sample_select_direct<Index, CAP, true>(a, s, total, nullptr);
}

template<typename Index>
__device__ void compact_exact_body(TopkSelectArgs a, Shared& s) {
    const unsigned row = blockIdx.x;
    constexpr unsigned slots = CAP / WARPS;
    constexpr unsigned extra_slots = 32;
    constexpr bool roomy_warp = slots >= 4 * 32;
    __shared__ unsigned extra_keys[THREADS];
    __shared__ unsigned extra_ids[THREADS];
    __shared__ unsigned survivors[WARPS];
    __shared__ float means[WARPS],squares[WARPS],pivot;
    unsigned t=threadIdx.x,lane=t&31,warp=t/32;
    int end=a.end_ptr?a.end_ptr[row]:int(a.vocab_size);
    if(end<int(max(512u,4u*a.topk)) || unsigned(end)>a.vocab_size){exact_body<Index>(a,s);return;}
    unsigned len=end;
    auto* x=static_cast<const unsigned*>(a.input)+uint64_t(row)*a.stride_input_batch;
    float sum=0.f,sq=0.f;
    // Four or more lane groups per warp leave room to target the geometric
    // midpoint of [k, 2k]. A denser sample reduces rank estimation variance.
    constexpr unsigned sample_budget = (roomy_warp ? 8u : 4u) * THREADS;
    constexpr float target_factor = roomy_warp ? 1.41421356f : 1.32f;
    const unsigned samples=min(min(2048u,sample_budget),len & ~127u);
    const unsigned groups=samples/128;
    // Each warp samples one aligned 128-value segment, spread uniformly over
    // the valid prefix. The entry guard guarantees at least four segments.
    for(unsigned vec=t;vec<samples/4;vec+=THREADS){
        unsigned start=((vec/32)*len/groups)&~3u;
        uint4 raw=*reinterpret_cast<const uint4*>(x+start+(vec&31)*4);
        float a0=__uint_as_float(raw.x),a1=__uint_as_float(raw.y);
        float a2=__uint_as_float(raw.z),a3=__uint_as_float(raw.w);
        sum+=(a0+a1)+(a2+a3);
        sq=fmaf(a0,a0,sq);sq=fmaf(a1,a1,sq);
        sq=fmaf(a2,a2,sq);sq=fmaf(a3,a3,sq);
    }
    for(unsigned d=16;d;d>>=1){sum+=__shfl_down_sync(0xffffffffu,sum,d);sq+=__shfl_down_sync(0xffffffffu,sq,d);}
    if(!lane){means[warp]=sum;squares[warp]=sq;}
    __syncthreads();
    if(!warp){
        sum=lane<WARPS?means[lane]:0;sq=lane<WARPS?squares[lane]:0;
        for(unsigned d=16;d;d>>=1){sum+=__shfl_down_sync(0xffffffffu,sum,d);sq+=__shfl_down_sync(0xffffffffu,sq,d);}
        if(!lane){float mean=sum/float(samples);pivot=fmaf(sqrtf(fmaxf(0.f,fmaf(-mean,mean,sq/float(samples)))),estimate_tail_z(len,a.topk,target_factor),mean);}
    }
    __syncthreads();
    const float lower = pivot;
    const unsigned lane_mask = (1u << lane) - 1;
    unsigned count = 0;
    float check = 0.f;
    // Each warp owns a contiguous range of candidate slots. A warp ballot
    // reserves positions without contending for an atomic counter.
    auto collect = [&](uint4 v, unsigned column, bool full) {
        const unsigned bits[] = {v.x, v.y, v.z, v.w};
        check += (__uint_as_float(v.x) + __uint_as_float(v.y)) +
                 (__uint_as_float(v.z) + __uint_as_float(v.w));
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const bool keep = (full || column + j < len) && __uint_as_float(bits[j]) >= lower;
            unsigned hits = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                unsigned slot = count + __popc(hits & lane_mask);
                if (slot < slots) {
                    s.keys[warp * slots + slot] = key_from_bits(bits[j]);
                    s.indices[warp * slots + slot] = column + j;
                } else {
                    if (slot < slots + extra_slots) {
                        unsigned i = warp*extra_slots + slot-slots;
                        extra_keys[i]=key_from_bits(bits[j]);
                        extra_ids[i]=column+j;
                    }
                }
            }
            count += __popc(hits);
        }
    };
    const unsigned full_tiles = len / 128;
    for (unsigned tile = warp; tile < full_tiles; tile += WARPS) {
        unsigned col = tile * 128 + lane * 4;
        collect(*reinterpret_cast<const uint4*>(x + col), col, true);
    }
    if (len % 128 && full_tiles % WARPS == warp) {
        unsigned col = full_tiles * 128 + lane * 4;
        collect(load4(x, col, len), col, false);
    }
    if (lane == 0) survivors[warp] = count;
    const bool nonfinite = (__float_as_uint(check) & 0x7fffffffu) >= 0x7f800000u;
    if (__syncthreads_or(count > slots + extra_slots || nonfinite)) {
        repair_compact_candidates<Index>(a, s, x, len, survivors, count, extra_keys, extra_ids, lower, nonfinite);
        return;
    }
    unsigned n = lane < WARPS ? survivors[lane] : 0;
    unsigned total = __reduce_add_sync(0xffffffffu, n);
    if (!candidate_count_valid(total, a.topk, CAP)) {
        exact_body<Index>(a,s);
        return;
    }
    unsigned preceding = __reduce_add_sync(0xffffffffu, lane < warp ? n : 0);
    refine_compact_range<Index,true>(a, s, total, count, preceding, extra_keys, extra_ids,row);
}


template<typename Index, bool COMPACT, bool SKIP_SHORT = false>
__global__ __launch_bounds__(THREADS,1) void exact_topk(TopkSelectArgs a) {
    if constexpr (SKIP_SHORT) {
        int end=a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
        if (end<=16384) return;
    }
    __shared__ Shared shared;
    static_assert(COMPACT);
    compact_exact_body<Index>(a,shared);
}


template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void compact_short_subset(TopkSelectArgs a) {
    if (a.end_ptr[blockIdx.x] >= 8192) return;
    __shared__ Shared shared;
    compact_exact_body<Index>(a, shared);
}

__device__ void collect_partition(TopkSelectArgs a) {
    struct PartStats {
        unsigned minimum[WARPS], warps[WARPS], threshold, count;
    };
    __shared__ PartStats s;
    __shared__ uint2 selected[SGLANG_PART_CAPACITY];
    const unsigned row=blockIdx.x,part=blockIdx.y,t=threadIdx.x;
    auto* meta=static_cast<unsigned*>(a.ppu_workspace)+(size_t(row)*a.ppu_split_count+part)*SGLANG_PART_WORDS;
    int e=a.end_ptr?a.end_ptr[row]:int(a.vocab_size);
    if (e<512 || e<=int(a.topk) || unsigned(e)>a.vocab_size) {if(t==0){meta[0]=0;meta[1]=1;}return;}
    const unsigned len=e;
    const auto* x=static_cast<const unsigned*>(a.input)+uint64_t(row)*a.stride_input_batch;
    if(t==0)s.count=0;
    __syncthreads();
    // A vector per thread covers eight aligned sample spans in a 256-thread
    // partition. Shorter rows use the span count that fits the valid range.
    const unsigned samples=len>=4*THREADS ? 4*THREADS : 512u;
    float mean=0.f,second=0.f;
    // Sample aligned runs spanning the row. Every CTA uses the same pivot,
    // so partition lists can be merged and certified against the whole row.
    for(unsigned j=4*t;j<samples;j+=4*THREADS){
        const unsigned tile=((j/128)*len/(samples/128)) & ~3u;
        uint4 values=*reinterpret_cast<const uint4*>(x+tile+(j&127u));
        unsigned bits[4]={values.x,values.y,values.z,values.w};
        #pragma unroll
        for(unsigned q=0;q<4;++q){
            float v=__uint_as_float(bits[q]);
            mean+=v;second=fmaf(v,v,second);
        }
    }
    for(unsigned d=16;d;d/=2){mean+=__shfl_down_sync(0xffffffffu,mean,d);second+=__shfl_down_sync(0xffffffffu,second,d);}
    if(!(t&31)){s.minimum[t/32]=__float_as_uint(mean);s.warps[t/32]=__float_as_uint(second);}
    __syncthreads();
    if(t<32){
        mean=t<WARPS?__uint_as_float(s.minimum[t]):0;second=t<WARPS?__uint_as_float(s.warps[t]):0;
        for(unsigned d=16;d;d/=2){mean+=__shfl_down_sync(0xffffffffu,mean,d);second+=__shfl_down_sync(0xffffffffu,second,d);}
        if(!t){mean/=samples;float sd=sqrtf(fmaxf(0.f,fmaf(-mean,mean,second/samples)));
            float z=len<4*a.topk?0.f:estimate_tail_z(len,a.topk)-.12f;s.threshold=__float_as_uint(fmaf(z,sd,mean));}
    }
    __syncthreads();
    const float lower=__uint_as_float(s.threshold);
    unsigned magnitude=0;
    auto scan = [&](uint4 v, unsigned i, bool full) {
        unsigned bits[4]={v.x,v.y,v.z,v.w};
        magnitude=max(magnitude,max(max(v.x&0x7fffffffu,v.y&0x7fffffffu),max(v.z&0x7fffffffu,v.w&0x7fffffffu)));
        unsigned keep=0;
        #pragma unroll
        for(unsigned j=0;j<4;++j)keep|=unsigned((full || i+j<len) && __uint_as_float(bits[j])>=lower)<<j;
        if(keep){
            unsigned pos=atomicAdd(&s.count,__popc(keep));
            #pragma unroll
            for(unsigned j=0;j<4;++j)if((keep>>j)&1){
                if(pos<SGLANG_PART_CAPACITY)selected[pos]=uint2{key_from_bits(bits[j]),i+j};
                ++pos;
            }
        }
    };
    // Handle the partial tile once. Each full tile is aligned by the compact
    // dispatch and uses one vector load per lane without per-value bounds tests.
    unsigned tile=(part+a.ppu_split_count*(t/32))*128;
    const unsigned step=a.ppu_split_count*WARPS*128;
    // The next independent vector can be fetched while this tile reserves
    // and writes its sparse candidates. Each partition keeps its tile order.
    for (; tile+step+128<=len; tile+=2*step) {
        const unsigned i=tile+(t&31)*4;
        const uint4 first=*reinterpret_cast<const uint4*>(x+i);
        const uint4 second=*reinterpret_cast<const uint4*>(x+i+step);
        scan(first,i,true);
        scan(second,i+step,true);
    }
    for (; tile+128<=len; tile+=step) {
        unsigned i=tile+(t&31)*4;
        scan(*reinterpret_cast<const uint4*>(x+i),i,true);
    }
    if (tile<len) {
        unsigned i=tile+(t&31)*4;
        scan(load4(x,i,len),i,false);
    }
    const bool nan=__syncthreads_or(magnitude>0x7f800000u);
    const unsigned total=s.count;
    if(t==0){meta[0]=total;meta[1]=unsigned(nan);}
    if (!nan && total<=SGLANG_PART_CAPACITY) {
        // The count check above synchronizes every sparse shared write. Flush
        // only complete lists, in consecutive key/index pairs across the warp.
        auto* pairs=reinterpret_cast<uint2*>(meta+2);
        for(unsigned pos=t;pos<total;pos+=THREADS)pairs[pos]=selected[pos];
    }
}
template<typename Index, bool SKIP_SHORT, unsigned CANDIDATE_CAP, bool DISTRIBUTED = false, bool RETAIN_UNDER = false>
__device__ void adaptive_speculative_body(TopkSelectArgs a, Shared& s, unsigned& origin, unsigned& shift,
                                          unsigned& candidate_key, uint2 (&candidates)[CANDIDATE_CAP]);

template<typename Index, bool RECOVER_UNDER>
__device__ void merge_partitions(TopkSelectArgs a) {
    __shared__ Shared s;
    __shared__ unsigned ends[32];
    unsigned row=blockIdx.x,t=threadIdx.x,lane=t&31;
    auto* meta=static_cast<const unsigned*>(a.ppu_workspace)+size_t(row)*a.ppu_split_count*SGLANG_PART_WORDS;
    if(t<32){
        unsigned count=lane<a.ppu_split_count ? meta[lane*SGLANG_PART_WORDS] : 0;
        bool error=lane<a.ppu_split_count && (count>SGLANG_PART_CAPACITY || meta[lane*SGLANG_PART_WORDS+1]);
        bool bad=__any_sync(0xffffffffu,error);
        for(unsigned delta=1;delta<32;delta*=2){
            unsigned v=__shfl_up_sync(0xffffffffu,count,delta);
            if(lane>=delta)count+=v;
        }
        ends[lane]=count;
        if(lane==31){s.count=count;s.nan=bad;}
    }
    __syncthreads();
    unsigned total=s.count;
    if constexpr (RECOVER_UNDER) {
        if (!s.nan && total < a.topk && a.end_ptr[row] >= 32768) {
            constexpr unsigned CAPACITY = 4096;
            __shared__ uint2 candidates[CAPACITY];
            __shared__ unsigned origin, shift, candidate_key;
            adaptive_speculative_body<Index, false, CAPACITY, true>(a, s, origin, shift, candidate_key, candidates);
            return;
        }
    }
    static_assert(SGLANG_PART_WORDS % 2 == 0);
    const auto* entries=reinterpret_cast<const uint2*>(meta+2);
    finish_certified_candidates<Index, true>(a, s, total, s.nan, entries, ends);
}


__device__ void collect_partition_reserve(TopkSelectArgs a) {
    struct PartStats {
        unsigned minimum[WARPS], warps[WARPS], threshold, count, reserve_threshold, reserve_count;
    };
    __shared__ PartStats s;
    __shared__ uint2 selected[SGLANG_PART_CAPACITY], reserve[SGLANG_PART_CAPACITY];
    const unsigned row=blockIdx.x,part=blockIdx.y,t=threadIdx.x;
    auto* meta=static_cast<unsigned*>(a.ppu_workspace)+(size_t(row)*a.ppu_split_count+part)*SGLANG_PART_WORDS;
    int e=a.end_ptr?a.end_ptr[row]:int(a.vocab_size);
    if (e<512 || e<=int(a.topk) || unsigned(e)>a.vocab_size) {if(t==0){meta[0]=0;meta[1]=0x80000000u;}return;}
    const unsigned len=e;
    const auto* x=static_cast<const unsigned*>(a.input)+uint64_t(row)*a.stride_input_batch;
    if(t==0)s.count=s.reserve_count=0;
    __syncthreads();
    // A vector per thread covers eight aligned sample spans in a 256-thread
    // partition. Shorter rows use the span count that fits the valid range.
    const unsigned samples=len>=4*THREADS ? 4*THREADS : 512u;
    float mean=0.f,second=0.f;
    // Sample aligned runs spanning the row. Every CTA uses the same pivot,
    // so partition lists can be merged and certified against the whole row.
    for(unsigned j=4*t;j<samples;j+=4*THREADS){
        const unsigned tile=((j/128)*len/(samples/128)) & ~3u;
        uint4 values=*reinterpret_cast<const uint4*>(x+tile+(j&127u));
        unsigned bits[4]={values.x,values.y,values.z,values.w};
        #pragma unroll
        for(unsigned q=0;q<4;++q){
            float v=__uint_as_float(bits[q]);
            mean+=v;second=fmaf(v,v,second);
        }
    }
    for(unsigned d=16;d;d/=2){mean+=__shfl_down_sync(0xffffffffu,mean,d);second+=__shfl_down_sync(0xffffffffu,second,d);}
    if(!(t&31)){s.minimum[t/32]=__float_as_uint(mean);s.warps[t/32]=__float_as_uint(second);}
    __syncthreads();
    if(t<32){
        mean=t<WARPS?__uint_as_float(s.minimum[t]):0;second=t<WARPS?__uint_as_float(s.warps[t]):0;
        for(unsigned d=16;d;d/=2){mean+=__shfl_down_sync(0xffffffffu,mean,d);second+=__shfl_down_sync(0xffffffffu,second,d);}
        if(!t){mean/=samples;float sd=sqrtf(fmaxf(0.f,fmaf(-mean,mean,second/samples)));
            float z=len<4*a.topk?0.f:estimate_tail_z(len,a.topk)-.12f;
            const float reserve_z=len<4*a.topk?z:estimate_tail_z(len,a.topk,2.50f)-.12f;
            s.threshold=__float_as_uint(fmaf(z,sd,mean));
            s.reserve_threshold=__float_as_uint(fmaf(reserve_z,sd,mean));}
    }
    __syncthreads();
    const float lower=__uint_as_float(s.threshold);
    const float rescue=__uint_as_float(s.reserve_threshold);
    unsigned magnitude=0;
    auto scan = [&](uint4 v, unsigned i, bool full) {
        unsigned bits[4]={v.x,v.y,v.z,v.w};
        magnitude=max(magnitude,max(max(v.x&0x7fffffffu,v.y&0x7fffffffu),max(v.z&0x7fffffffu,v.w&0x7fffffffu)));
        unsigned keep=0, lower_keep=0;
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            const bool valid=full || i+j<len;
            const float score=__uint_as_float(bits[j]);
            keep|=unsigned(valid && score>=lower)<<j;
            lower_keep|=unsigned(valid && score>=rescue && score<lower)<<j;
        }
        auto stash = [&](unsigned mask, unsigned* count, uint2* pairs) {
            if (!mask) return;
            unsigned pos=atomicAdd(count,__popc(mask));
            #pragma unroll
            for(unsigned j=0;j<4;++j)if((mask>>j)&1){
                if(pos<SGLANG_PART_CAPACITY)pairs[pos]=uint2{key_from_bits(bits[j]),i+j};
                ++pos;
            }
        };
        stash(keep,&s.count,selected);
        stash(lower_keep,&s.reserve_count,reserve);
    };
    // Handle the partial tile once. Each full tile is aligned by the compact
    // dispatch and uses one vector load per lane without per-value bounds tests.
    unsigned tile=(part+a.ppu_split_count*(t/32))*128;
    const unsigned step=a.ppu_split_count*WARPS*128;
    // The next independent vector can be fetched while this tile reserves
    // and writes its sparse candidates. Each partition keeps its tile order.
    for (; tile+step+128<=len; tile+=2*step) {
        const unsigned i=tile+(t&31)*4;
        const uint4 first=*reinterpret_cast<const uint4*>(x+i);
        const uint4 second=*reinterpret_cast<const uint4*>(x+i+step);
        scan(first,i,true);
        scan(second,i+step,true);
    }
    for (; tile+128<=len; tile+=step) {
        unsigned i=tile+(t&31)*4;
        scan(*reinterpret_cast<const uint4*>(x+i),i,true);
    }
    if (tile<len) {
        unsigned i=tile+(t&31)*4;
        scan(load4(x,i,len),i,false);
    }
    const bool nan=__syncthreads_or(magnitude>0x7f800000u);
    const unsigned total=s.count, rescue_count=s.reserve_count;
    // The FP32 API limits the valid length to less than 2^23.
    if(t==0){meta[0]=total;meta[1]=(unsigned(nan)<<31) | (total+rescue_count);}
    auto* pairs=reinterpret_cast<uint2*>(meta+2);
    if (!nan && total<=SGLANG_PART_CAPACITY)
        for(unsigned pos=t;pos<total;pos+=THREADS)pairs[pos]=selected[pos];
    // Publish the lower band only when the complete union fits. The
    // primary prefix is still usable if its own count passed certification.
    if (!nan && total+rescue_count<=SGLANG_PART_CAPACITY)
        for(unsigned pos=t;pos<rescue_count;pos+=THREADS)pairs[total+pos]=reserve[pos];
}
template<typename Index>
__device__ void merge_partitions_reserve(TopkSelectArgs a) {
    __shared__ Shared s;
    __shared__ unsigned ends[32];
    unsigned row=blockIdx.x,t=threadIdx.x,lane=t&31;
    auto* meta=static_cast<const unsigned*>(a.ppu_workspace)+size_t(row)*a.ppu_split_count*SGLANG_PART_WORDS;
    if(t<32){
        const bool active=lane<a.ppu_split_count;
        const auto* part=active ? meta+lane*SGLANG_PART_WORDS : meta;
        const unsigned primary=active ? part[0] : 0;
        const unsigned reserve=active ? (part[1] & 0x7fffffffu) : 0;
        const bool invalid=__any_sync(0xffffffffu, active && (part[1] >> 31));
        const bool reserve_overflow=__any_sync(0xffffffffu, reserve>SGLANG_PART_CAPACITY);
        const unsigned reserve_total=__reduce_add_sync(0xffffffffu,reserve);
        const bool use_reserve=__reduce_add_sync(0xffffffffu,primary)<a.topk &&
            !invalid && !reserve_overflow && candidate_count_valid(reserve_total,a.topk,4096u);
        unsigned count=use_reserve ? reserve : primary;
        bool bad=invalid || __any_sync(0xffffffffu,count>SGLANG_PART_CAPACITY);
        for(unsigned delta=1;delta<32;delta*=2){
            unsigned v=__shfl_up_sync(0xffffffffu,count,delta);
            if(lane>=delta)count+=v;
        }
        ends[lane]=count;
        if(lane==31){s.count=count;s.nan=bad;}
    }
    __syncthreads();
    unsigned total=s.count;
    static_assert(SGLANG_PART_WORDS % 2 == 0);
    const auto* entries=reinterpret_cast<const uint2*>(meta+2);
    finish_certified_candidates<Index, true>(a, s, total, s.nan, entries, ends);
}


template<bool LOCAL,bool PARTITIONED=false,bool RESERVE=false>
__global__ void sample_collect(TopkSelectArgs a) {
    if constexpr(RESERVE) collect_partition_reserve(a);
    else if constexpr(PARTITIONED) collect_partition(a);
    else sample_collect_body<LOCAL>(a);
}
template<typename Index,bool PARTITIONED=false,bool RESERVE=false,bool RECOVER_UNDER=false>
__global__ __launch_bounds__(THREADS,1) void sample_finish(TopkSelectArgs a) {
    if constexpr(RESERVE) merge_partitions_reserve<Index>(a);
    else if constexpr(PARTITIONED) merge_partitions<Index, RECOVER_UNDER>(a);
    else {__shared__ Shared shared;sample_finish_body<Index>(a,shared);}
}

// Included in each CTA namespace. Sample moments narrow the range covered by
// the histogram. The complete histogram, not the estimate, certifies the rank.
template<typename Index, bool SKIP_SHORT = false>
__global__ __launch_bounds__(THREADS, 1) void adaptive_exact_topk(TopkSelectArgs a) {
    constexpr unsigned SAMPLE_COUNT = 2048;
    constexpr unsigned SEGMENT = 128;
    constexpr unsigned SEGMENTS = SAMPLE_COUNT / SEGMENT;
    constexpr unsigned INTERIOR = BINS - 2;
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5, row = blockIdx.x;
    __shared__ Shared s;
    __shared__ unsigned origin, shift;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if constexpr (SKIP_SHORT) {
        if (end <= 16384) return;
    }
    if (end < int(max(16384u, 4 * a.topk)) || unsigned(end) > a.vocab_size) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned len = end;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    float sum = 0.f, squares = 0.f;
    for (unsigned vector = t; vector < SAMPLE_COUNT / 4; vector += THREADS) {
        const unsigned segment = (vector / (SEGMENT / 4) * len / SEGMENTS) & ~3u;
        const uint4 v = *reinterpret_cast<const uint4*>(scores + segment + (vector & 31) * 4);
        const float x0 = __uint_as_float(v.x), x1 = __uint_as_float(v.y);
        const float x2 = __uint_as_float(v.z), x3 = __uint_as_float(v.w);
        sum += (x0 + x1) + (x2 + x3);
        squares = fmaf(x0, x0, squares);
        squares = fmaf(x1, x1, squares);
        squares = fmaf(x2, x2, squares);
        squares = fmaf(x3, x3, squares);
    }
    for (unsigned step = 16; step; step >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
        squares += __shfl_down_sync(0xffffffffu, squares, step);
    }
    if (!lane) {
        s.minimum[warp] = __float_as_uint(sum);
        s.warps[warp] = __float_as_uint(squares);
    }
    for (unsigned bin = t; bin < BINS; bin += THREADS) s.hist[bin] = 0;
    __syncthreads();
    if (!warp) {
        sum = lane < WARPS ? __uint_as_float(s.minimum[lane]) : 0.f;
        squares = lane < WARPS ? __uint_as_float(s.warps[lane]) : 0.f;
        for (unsigned step = 16; step; step >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, step);
            squares += __shfl_down_sync(0xffffffffu, squares, step);
        }
        if (!lane) {
            constexpr unsigned INVALID_SHIFT = 32;
            const float mean = sum / SAMPLE_COUNT;
            const float sd = sqrtf(fmaxf(0.f, fmaf(-mean, mean, squares / SAMPLE_COUNT)));
            const unsigned lo = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, 4.f), sd, mean));
            const unsigned hi = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, .25f), sd, mean));
            const unsigned le = key_from_bits(lo), he = key_from_bits(hi);
            origin = le;
            shift = INVALID_SHIFT;
            if ((lo & 0x7fffffffu) < 0x7f800000u && (hi & 0x7fffffffu) < 0x7f800000u && le < he) {
                const unsigned sized = unsigned(max(0, 24 - __clz(he - le)));
                if (uint64_t(le) + (uint64_t(INTERIOR) << sized) <= 0xffffffffu) shift = sized;
            }
            s.write = s.count = s.nan = 0;
        }
    }
    __syncthreads();
    if (shift >= 32) {
        exact_body<Index>(a, s);
        return;
    }

    const unsigned base_key = origin, bits_shift = shift;
    unsigned below = 0, above = 0, magnitude = 0;
    auto histogram = [&](uint4 v, unsigned start, bool full) {
        const unsigned bits[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (full || start + j < len) {
                magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                const unsigned key = key_from_bits(bits[j]);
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
        exact_body<Index>(a, s);
        return;
    }
    select_hist<BINS>(s, a.topk);
    const unsigned bin = s.threshold, ties = s.equal;
    if (!bin || bin == BINS - 1 || ties > CAP) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned start = base_key + ((bin - 1) << bits_shift);
    const uint2 bounds{start, start + (1u << bits_shift)};
    const unsigned higher = s.above, remaining = a.topk - s.above;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    collect_exact<Index, false>(a, s, scores, out, len, bounds, true, offset);
    __syncthreads();
    if (ties == remaining) {
        finish_small_rank_bucket<Index, true>(out, offset, s, higher, ties, remaining);
    } else if (ties <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, higher, ties, remaining);
    } else {
        // The first two scans already wrote the higher ranks and filled
        // this complete boundary list. Select only the remaining ranks.
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<Index, CAP, true>(selection, s, ties, nullptr);
    }
}

__device__ unsigned distributed_sample_pivot(const unsigned* scores, unsigned len, unsigned k, Shared& s) {
    constexpr unsigned GROUPS = (512 + THREADS - 1) / THREADS;
    const unsigned t = threadIdx.x, lane = t & 31;
    unsigned raw[4 * GROUPS] = {};
    #pragma unroll
    for (unsigned group = 0; group < GROUPS; ++group) {
        const unsigned vector = t + group * THREADS;
        if (vector < 512) {
            const unsigned start = unsigned(uint64_t(vector) * len / 512) & ~3u;
            const uint4 v = *reinterpret_cast<const uint4*>(scores + start);
            raw[4 * group] = key_from_bits(v.x);
            raw[4 * group + 1] = key_from_bits(v.y);
            raw[4 * group + 2] = key_from_bits(v.z);
            raw[4 * group + 3] = key_from_bits(v.w);
        }
    }
    const uint64_t numerator = uint64_t(k) * 2048 * 20, denominator = uint64_t(len) * 8;
    unsigned remain = min(2048u, unsigned((numerator + denominator - 1) / denominator) + 8u);
    unsigned prefix = 0, mask = 0;
    #pragma unroll
    for (int bits_shift = 24; bits_shift >= 0; bits_shift -= 8) {
        for (unsigned bin = t; bin < 256; bin += THREADS) s.hist[bin] = 0;
        __syncthreads();
        #pragma unroll
        for (unsigned group = 0; group < GROUPS; ++group) {
            const bool valid = t + group * THREADS < 512;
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
        select_hist<256>(s, remain);
        remain -= s.above;
        prefix |= s.threshold << bits_shift;
        mask |= 255u << bits_shift;
        __syncthreads();
    }
    return prefix;
}

// The certified primary list is complete on entry. The second pass appends
// exactly the keys in [lower, upper) to the retained count and indices.
template<unsigned Capacity>
__device__ __forceinline__ unsigned extend_underfilled(unsigned k, Shared& s,
                const unsigned* x, unsigned len, unsigned upper, uint2 (&candidates)[Capacity]) {
    const unsigned lower = distributed_sample_pivot(x, len, k, s);
    if (lower >= upper) return s.eqwrite;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto append = [&](uint4 values, unsigned col, bool full) {
        const unsigned bits[] = {values.x, values.y, values.z, values.w};
        unsigned keys[4], keep = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            keys[j] = key_from_bits(bits[j]);
            keep |= unsigned((full || col+j < len) && keys[j] >= lower && keys[j] < upper) << j;
        }
        if (__any_sync(0xffffffffu, keep)) {
            const uint4 slots = reserve_sample(&s.eqwrite, keep);
            const unsigned positions[] = {slots.x, slots.y, slots.z, slots.w};
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if ((keep & (1u<<j)) && positions[j] < Capacity)
                    candidates[positions[j]] = uint2{keys[j], col+j};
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
    return s.eqwrite;
}

// Included in each CTA namespace. Try one scan for a complete list.
// If the count falls outside capacity, certify the rank using the same
// sample's histogram range and the full row.
template<typename Index, bool SKIP_SHORT, unsigned CANDIDATE_CAP, bool DISTRIBUTED, bool RETAIN_UNDER>
__device__ void adaptive_speculative_body(TopkSelectArgs a, Shared& s, unsigned& origin, unsigned& shift,
                                          unsigned& candidate_key, uint2 (&candidates)[CANDIDATE_CAP]) {
    constexpr unsigned SAMPLE_COUNT = 2048;
    constexpr unsigned SEGMENT = 128;
    constexpr unsigned SEGMENTS = SAMPLE_COUNT / SEGMENT;
    constexpr unsigned INTERIOR = BINS - 2;
    static_assert(CANDIDATE_CAP == 4096 || CANDIDATE_CAP == 8192);
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5, row = blockIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if constexpr (SKIP_SHORT) {
        if (a.vocab_size <= 16384 ? end < 8192 : end <= 16384) return;
    }
    const unsigned minimum_length = a.vocab_size <= 16384 ? 8192u : 16384u;
    if (end < int(max(minimum_length, 4 * a.topk)) || unsigned(end) > a.vocab_size) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned len = end;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    float sum = 0.f, squares = 0.f;
    for (unsigned vector = t; vector < SAMPLE_COUNT / 4; vector += THREADS) {
        const unsigned segment = (vector / (SEGMENT / 4) * len / SEGMENTS) & ~3u;
        const uint4 v = *reinterpret_cast<const uint4*>(scores + segment + (vector & 31) * 4);
        const float x0 = __uint_as_float(v.x), x1 = __uint_as_float(v.y);
        const float x2 = __uint_as_float(v.z), x3 = __uint_as_float(v.w);
        sum += (x0 + x1) + (x2 + x3);
        squares = fmaf(x0, x0, squares);
        squares = fmaf(x1, x1, squares);
        squares = fmaf(x2, x2, squares);
        squares = fmaf(x3, x3, squares);
    }
    for (unsigned step = 16; step; step >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
        squares += __shfl_down_sync(0xffffffffu, squares, step);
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
        if (!lane) {
            constexpr unsigned INVALID_SHIFT = 32;
            const float mean = sum / SAMPLE_COUNT;
            const float sd = sqrtf(fmaxf(0.f, fmaf(-mean, mean, squares / SAMPLE_COUNT)));
            const unsigned lo = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, 4.f), sd, mean));
            const unsigned hi = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, .25f), sd, mean));
            const unsigned le = key_from_bits(lo), he = key_from_bits(hi);
            const float limit = a.vocab_size <= 32768 ? 3.0f : 4.f;
            const float margin = fminf(limit, float(CANDIDATE_CAP) / (2.f * a.topk));
            candidate_key = key_from_bits(__float_as_uint(fmaf(estimate_tail_z(len, a.topk, margin),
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
    if (shift >= 32) {
        exact_body<Index>(a, s);
        return;
    }
    for (unsigned attempt = 0; attempt < (DISTRIBUTED ? 2u : 1u); ++attempt) {
        const unsigned capture_key = candidate_key;
        unsigned magnitude = 0;
        auto histogram = [&](uint4 v, unsigned start, bool full) {
            const unsigned bits[4] = {v.x, v.y, v.z, v.w};
            unsigned keep = 0, keys[4];
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (full || start + j < len) {
                    magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                    const unsigned key = key_from_bits(bits[j]);
                    keys[j] = key;
                    keep |= unsigned(key >= capture_key) << j;
                }
            }
            if (__any_sync(0xffffffffu, keep)) {
                const uint4 assigned = reserve_sample(&s.eqwrite, keep);
                const unsigned positions[4] = {assigned.x, assigned.y, assigned.z, assigned.w};
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    if ((keep & (1u << j)) && positions[j] < CANDIDATE_CAP)
                        candidates[positions[j]] = uint2{keys[j], start + j};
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
        const bool nan = __any_sync(0xffffffffu, magnitude > 0x7f800000u);
        if (!lane) {
            if (nan) atomicOr(&s.nan, 1u);
        }
        __syncthreads();
        if (s.nan) {
            exact_body<Index>(a, s);
            return;
        }
        unsigned total = s.eqwrite;
        if constexpr (RETAIN_UNDER) {
            if (total < a.topk) {
                total = extend_underfilled<CANDIDATE_CAP>(a.topk,s,scores,len,capture_key,candidates);
            }
        }
        // Certification uses the observed full-row count. An over-capacity
        // list cannot authorize output, regardless of how many items fit.
        if (candidate_count_valid(total, a.topk, CANDIDATE_CAP)) {
            if (total <= 1024) sample_select_direct<Index, 1024>(a, s, total, candidates);
            else if (total <= 2048) sample_select_direct<Index, 2048>(a, s, total, candidates);
            else if (total <= 4096) sample_select_direct<Index, 4096>(a, s, total, candidates);
            else if constexpr (CANDIDATE_CAP > 4096)
                sample_select_direct<Index, CANDIDATE_CAP>(a, s, total, candidates);
            return;
        }
        if constexpr (DISTRIBUTED) {
            if (attempt == 0) {
                const unsigned pivot = distributed_sample_pivot(scores, len, a.topk, s);
                if (!t) {
                    candidate_key = pivot;
                    s.eqwrite = 0;
                }
                __syncthreads();
            }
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
                const unsigned key = key_from_bits(bits[j]);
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
        exact_body<Index>(a, s);
        return;
    }
    select_hist<BINS>(s, a.topk);
    const unsigned bin = s.threshold, ties = s.equal;
    if (!bin || bin == BINS - 1 || ties > CAP) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned start = base_key + ((bin - 1) << bits_shift);
    const uint2 bounds{start, start + (1u << bits_shift)};
    const unsigned higher = s.above, remaining = a.topk - s.above;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    collect_exact<Index, false>(a, s, scores, out, len, bounds, true, offset);
    __syncthreads();
    if (ties == remaining) {
        finish_small_rank_bucket<Index, true>(out, offset, s, higher, ties, remaining);
    } else if (ties <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, higher, ties, remaining);
    } else {
        // The first two scans already wrote the higher ranks and filled
        // this complete boundary list. Select only the remaining ranks.
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<Index, CAP, true>(selection, s, ties, nullptr);
    }
}

// SGLang exact-mode streaming: certify a boundary with a full-row histogram,
// emit complete higher bins and refine an oversized boundary without restarting.
// The coarse key below is integer-only. Its saturation bins are refined as well.
struct StreamingHistogram {
    unsigned hist[4096], warps[WARPS];
    unsigned threshold, above, equal;
};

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

template<typename Index>
__device__ void streaming_exact(TopkSelectArgs a, Shared& s, StreamingHistogram& coarse_hist) {
    const unsigned t = threadIdx.x, row = blockIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    if (end <= int(a.topk) || unsigned(end) > a.vocab_size) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned len = unsigned(end);
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    for (unsigned b = t; b < 4096; b += THREADS) coarse_hist.hist[b] = 0;
    if (!t) s.write = s.count = 0;
    __syncthreads();
    unsigned magnitude = 0;
    auto count = [&](unsigned bits) {
        magnitude = max(magnitude, bits & 0x7fffffffu);
        atomicAdd(&coarse_hist.hist[stream_bin(bits)], 1u);
    };
    for (unsigned col = 4 * t; col + 3 < len; col += 4 * THREADS) {
        const uint4 v = load4(scores, col, len);
        count(v.x); count(v.y); count(v.z); count(v.w);
    }
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    if (__syncthreads_or(magnitude > 0x7f800000u)) {
        exact_body<Index>(a, s);
        return;
    }
    select_hist<4096>(coarse_hist, a.topk);
    uint2 bounds = stream_bounds(coarse_hist.threshold);
    unsigned population = coarse_hist.equal, remaining = a.topk - coarse_hist.above;
    unsigned previous_hi = 0xffffffffu;
    // Each oversized digit accounts for 8 more significant bits of the actual
    // interval. s.write accumulates disjoint higher bands over successive passes.
    for (unsigned pass = 0;; ++pass) {

        if (pass == 0 && population <= CAP) {
            collect_exact<Index, false>(a, s, scores, out, len, bounds, true, offset);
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
            const unsigned key = key_from_bits(scores[col]);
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
        select_hist<BINS>(s, remaining);
        const unsigned digit = s.threshold;
        remaining -= s.above;
        population = s.equal;
        previous_hi = bounds.y;
        bounds.x += digit << digit_shift;
        bounds.y = bounds.x + min(previous_hi - bounds.x, 1u << digit_shift);
        __syncthreads();
    }
    const unsigned higher = a.topk - remaining;
    if (remaining == population) {
        finish_small_rank_bucket<Index, true>(out, offset, s, higher, population, remaining);
    } else if (population <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, higher, population, remaining);
    } else {
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<Index, CAP, true>(selection, s, population, nullptr);
    }
}

template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void stream_exact_long_subset(TopkSelectArgs a) {
    const int end = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    if (end <= 16384) return;
    __shared__ Shared state;
    __shared__ StreamingHistogram coarse_hist;
    streaming_exact<Index>(a, state, coarse_hist);
}

template<typename Index, bool SKIP_SHORT = false, unsigned CANDIDATE_CAP = 8192, bool DISTRIBUTED = false, bool RETAIN_UNDER = false>
__global__ __launch_bounds__(THREADS, 1) void adaptive_speculative_topk(TopkSelectArgs a) {
    __shared__ Shared s;
    __shared__ unsigned origin, shift, candidate_key;
    __shared__ uint2 candidates[CANDIDATE_CAP];
    adaptive_speculative_body<Index, SKIP_SHORT, CANDIDATE_CAP, DISTRIBUTED, RETAIN_UNDER>(a, s, origin, shift, candidate_key, candidates);
}

template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void compact_medium_select(TopkSelectArgs a) {
    __shared__ Shared s;
    if (a.end_ptr[blockIdx.x] <= 16384) {
        compact_exact_body<Index>(a, s);
        return;
    }
    __shared__ unsigned origin, shift, candidate_key;
    __shared__ uint2 candidates[4096];
    adaptive_speculative_body<Index, false, 4096>(a, s, origin, shift, candidate_key, candidates);
}

template<typename Index>
__device__ void finish_failed_interval(TopkSelectArgs a, Shared& s, const unsigned* scores, Index* out,
                                       unsigned len, int offset, uint2 bounds, unsigned population, unsigned remaining) {
    const unsigned t = threadIdx.x;
    unsigned previous_hi = 0xffffffffu;
    // Each oversized digit accounts for 8 more significant bits of the actual
    // interval. s.write accumulates disjoint higher bands over successive passes.
    for (unsigned pass = 0;; ++pass) {

        if (pass == 0 && population <= CAP) {
            collect_exact<Index, false>(a, s, scores, out, len, bounds, true, offset);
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
            const unsigned key = key_from_bits(scores[col]);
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
        select_hist<BINS>(s, remaining);
        const unsigned digit = s.threshold;
        remaining -= s.above;
        population = s.equal;
        previous_hi = bounds.y;
        bounds.x += digit << digit_shift;
        bounds.y = bounds.x + min(previous_hi - bounds.x, 1u << digit_shift);
        __syncthreads();
    }
    const unsigned higher = a.topk - remaining;
    if (remaining == population) {
        finish_small_rank_bucket<Index, true>(out, offset, s, higher, population, remaining);
    } else if (population <= 64) {
        finish_small_rank_bucket<Index, false>(out, offset, s, higher, population, remaining);
    } else {
        auto selection = a;
        selection.topk = remaining;
        selection.output_index = out + higher;
        selection.stride_output_index_batch = 0;
        sample_select_direct<Index, CAP, true>(selection, s, population, nullptr);
    }
}

// A certified failed scan fixes the rank on one side of cutoff. Histogram only
// that side. Intersect its exact boundary with the known side before collecting.
template<typename Index>
__device__ __forceinline__ void recover_failed_count(TopkSelectArgs a, Shared& s, StreamingHistogram& hist,
                                                  unsigned len, unsigned cutoff, unsigned total) {
    const unsigned t = threadIdx.x, row = blockIdx.x;
    const unsigned* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    auto* out = static_cast<Index*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    const bool under = total < a.topk;
    const unsigned rank = under ? a.topk - total : a.topk;
    for (unsigned i = t; i < 4096; i += THREADS) hist.hist[i] = 0;
    if (!t) s.write = s.count = 0;
    __syncthreads();
    const auto count = [&](unsigned bits) {
        const bool high = key_from_bits(bits) >= cutoff;
        if (high != under) atomicAdd(&hist.hist[stream_bin(bits)], 1u);
    };
    for (unsigned col = 4 * t; col + 3 < len; col += 4 * THREADS) {
        const uint4 v = load4(scores, col, len);
        count(v.x); count(v.y); count(v.z); count(v.w);
    }
    if (t < (len & 3u)) count(scores[(len & ~3u) + t]);
    __syncthreads();
    select_hist<4096>(hist, rank);
    const unsigned population = hist.equal, remaining = rank - hist.above;
    uint2 bounds = stream_bounds(hist.threshold);
    if (under) bounds.y = min(bounds.y, cutoff);
    else bounds.x = max(bounds.x, cutoff);
    // In an underfilled row the high side contributes exactly total indices.
    // Full-row collection of all keys >= bounds.y emits them exactly once.

    finish_failed_interval<Index>(a, s, scores, out, len, offset, bounds, population, remaining);
}

template<typename Index>
__global__ __launch_bounds__(THREADS, 1) void recover_speculative_topk(TopkSelectArgs a) {
    constexpr unsigned CANDIDATE_CAP = 4096;
    __shared__ Shared s;
    __shared__ unsigned origin, shift, candidate_key;
    __shared__ union { unsigned list[CANDIDATE_CAP]; StreamingHistogram histogram; } work;
    auto& candidates = work.list;
    constexpr unsigned SAMPLE_COUNT = 2048;
    constexpr unsigned SEGMENT = 128;
    constexpr unsigned SEGMENTS = SAMPLE_COUNT / SEGMENT;
    constexpr unsigned INTERIOR = BINS - 2;
    static_assert(CANDIDATE_CAP == 4096 || CANDIDATE_CAP == 8192);
    const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5, row = blockIdx.x;
    const int end = a.end_ptr ? a.end_ptr[row] : int(a.vocab_size);
    const unsigned minimum_length = a.vocab_size <= 16384 ? 8192u : 16384u;
    if (end < int(max(minimum_length, 4 * a.topk)) || unsigned(end) > a.vocab_size) {
        exact_body<Index>(a, s);
        return;
    }
    const unsigned len = end;
    const auto* scores = static_cast<const unsigned*>(a.input) + uint64_t(row) * a.stride_input_batch;
    float sum = 0.f, squares = 0.f;
    for (unsigned vector = t; vector < SAMPLE_COUNT / 4; vector += THREADS) {
        const unsigned segment = (vector / (SEGMENT / 4) * len / SEGMENTS) & ~3u;
        const uint4 v = *reinterpret_cast<const uint4*>(scores + segment + (vector & 31) * 4);
        const float x0 = __uint_as_float(v.x), x1 = __uint_as_float(v.y);
        const float x2 = __uint_as_float(v.z), x3 = __uint_as_float(v.w);
        sum += (x0 + x1) + (x2 + x3);
        squares = fmaf(x0, x0, squares);
        squares = fmaf(x1, x1, squares);
        squares = fmaf(x2, x2, squares);
        squares = fmaf(x3, x3, squares);
    }
    for (unsigned step = 16; step; step >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
        squares += __shfl_down_sync(0xffffffffu, squares, step);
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
        if (!lane) {
            constexpr unsigned INVALID_SHIFT = 32;
            const float mean = sum / SAMPLE_COUNT;
            const float sd = sqrtf(fmaxf(0.f, fmaf(-mean, mean, squares / SAMPLE_COUNT)));
            const unsigned lo = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, 4.f), sd, mean));
            const unsigned hi = __float_as_uint(fmaf(estimate_tail_z(len, a.topk, .25f), sd, mean));
            const unsigned le = key_from_bits(lo), he = key_from_bits(hi);
            const float limit = a.vocab_size <= 32768 ? 3.0f : 4.f;
            const float margin = fminf(limit, float(CANDIDATE_CAP) / (2.f * a.topk));
            candidate_key = key_from_bits(__float_as_uint(fmaf(estimate_tail_z(len, a.topk, margin),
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
    if (shift >= 32) {
        exact_body<Index>(a, s);
        return;
    }
    {
        const unsigned capture_key = candidate_key;
        unsigned magnitude = 0;
        auto histogram = [&](uint4 v, unsigned start, bool full) {
            const unsigned bits[4] = {v.x, v.y, v.z, v.w};
            unsigned keep = 0;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (full || start + j < len) {
                    magnitude = max(magnitude, bits[j] & 0x7fffffffu);
                    const unsigned key = key_from_bits(bits[j]);
                    keep |= unsigned(key >= capture_key) << j;
                }
            }
            if (__any_sync(0xffffffffu, keep)) {
                const uint4 assigned = reserve_sample(&s.eqwrite, keep);
                const unsigned positions[4] = {assigned.x, assigned.y, assigned.z, assigned.w};
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    if ((keep & (1u << j)) && positions[j] < CANDIDATE_CAP)
                        candidates[positions[j]] = start + j;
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
        const bool nan = __any_sync(0xffffffffu, magnitude > 0x7f800000u);
        if (!lane) {
            if (nan) atomicOr(&s.nan, 1u);
        }
        __syncthreads();
        if (s.nan) {
            exact_body<Index>(a, s);
            return;
        }
        unsigned total = s.eqwrite;
        // Certification uses the observed full-row count. An over-capacity
        // list cannot authorize output, regardless of how many items fit.
        if (candidate_count_valid(total, a.topk, CANDIDATE_CAP)) {
            if (total <= 1024) sample_select_direct<Index, 1024, false, false, true>(a, s, total, reinterpret_cast<const uint2*>(candidates));
            else if (total <= 2048) sample_select_direct<Index, 2048, false, false, true>(a, s, total, reinterpret_cast<const uint2*>(candidates));
            else if (total <= 4096) sample_select_direct<Index, 4096, false, false, true>(a, s, total, reinterpret_cast<const uint2*>(candidates));
            
            return;
        }
        recover_failed_count<Index>(a, s, work.histogram, len, capture_key, total);
    }
}


#if PPU_TOPK_THREADS == 1024
// The original pivot and full-row collection have completed. Every candidate
// at or above primary is already in pairs. Only an underfilled row enters.
__device__ __forceinline__ unsigned complete_underfilled_band(
    const TopkSelectArgs& a, Shared& s, unsigned len, unsigned primary,
    unsigned higher, uint2* pairs, unsigned& lower, unsigned& band_count) {
    const unsigned t = threadIdx.x, lane = t & 31;
    const unsigned* x = static_cast<const unsigned*>(a.input) +
                        uint64_t(blockIdx.x) * a.stride_input_batch;
    unsigned samples = min(len, len >= 262144 ? 8192u : len >= 131072 ? 4096u :
                                len >= 65536 ? 1024u : 512u);
    if (len >= 65536) {
        const unsigned power = 32u - __clz(len - 1u);
        samples = max(samples, min(16384u, 1u << (power - 5u)));
    }
    constexpr unsigned ITEMS = 16384u / THREADS;
    unsigned raw[ITEMS], local = 0;
    for (unsigned b = t; b < BINS; b += THREADS) s.hist[b] = 0;
    if (!t) s.count = 0;
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0; j < ITEMS; ++j) {
        const unsigned i = t + j * THREADS;
        raw[j] = 0;
        if (i < samples) {
            const uint64_t col = uint64_t(i >> 5) * len / (samples >> 5) + (i & 31u);
            raw[j] = x[col];
            local += key_from_bits(raw[j]) >= primary;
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
    select_hist<BINS>(s, rank);
    const unsigned bin = s.threshold, residual = rank - s.above;
    lower = coarse_bounds(bin).x;
    if (bin == 0 || bin == BINS - 1) {
        __syncthreads();
        lower = refine_saturated_sample(s, raw, samples, bin, residual, 16);
    }
    lower = min(primary, lower);
    // Use the same floating-point predicate as sample_collect, including the
    // equality of signed zero, so the two lists cannot share an index.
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
                pairs[higher + slots[j]] = uint2{key_from_bits(bits[j]), unsigned(col + j)};
    }
    __syncthreads();
    band_count = s.count;
    return band_count <= capacity && band_count >= a.topk - higher ? higher + band_count : higher;
}
__global__ __launch_bounds__(THREADS, 1) void sample_finish_failed_band(TopkSelectArgs a) {
    __shared__ Shared s;
    const int length = a.end_ptr ? a.end_ptr[blockIdx.x] : int(a.vocab_size);
    const unsigned* meta = sample_meta(a, blockIdx.x);
    const unsigned first = meta[1];
    const bool invalid = length < 0 || unsigned(length) > a.vocab_size || unsigned(length) <= a.topk || meta[2];
    auto* pairs = reinterpret_cast<uint2*>(sample_meta(a, blockIdx.x) + 8);
    unsigned total = first, lower = 0, band_count = 0;
    if (!invalid && first < a.topk) {
        total = complete_underfilled_band(a, s, unsigned(length), meta[0], first, pairs, lower, band_count);
    }
    
    finish_certified_candidates<int, false>(a, s, total, invalid, pairs);
}
#endif
