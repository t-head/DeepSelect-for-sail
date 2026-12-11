#include "topk_select.h"
#include "topk_sampled_long.cuh"

namespace topk_select_bf16_normal {
namespace {

using PagedConfig = Config512<int32_t, false, false>;
using PagedBase = topk_select_common::TopkSelectKernelBase<PagedConfig>;

struct PageMap {
    const int32_t *row;
    uint32_t bits;
    __device__ __forceinline__ int32_t operator()(uint32_t idx) const {
        return (uint32_t(__ldg(row + (idx >> bits))) << bits) | (idx & ((1u << bits) - 1u));
    }
};

template<class Kernel>
__launch_bounds__(Kernel::NUM_THREADS, 1)
__global__ void paged_sampled_kernel(__grid_constant__ const TopkSelectArgs args,
                                    const int32_t *pages, uint64_t stride, uint32_t bits) {
    Kernel::template topk_select_kernel_devfunc<false>(args, blockIdx.x, nullptr,
        PageMap{pages + uint64_t(blockIdx.x) * stride, bits});
}

template<class Kernel>
__launch_bounds__(Kernel::NUM_THREADS)
__global__ void paged_short_kernel(__grid_constant__ const TopkSelectArgs args,
                                  const int32_t *pages, uint64_t stride, uint32_t bits) {
    Kernel::topk_select_kernel_devfunc(args, blockIdx.x, PageMap{pages + uint64_t(blockIdx.x) * stride, bits});
}

template<uint32_t Capacity, uint32_t Threads>
void launch_short(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    using Kernel = std::conditional_t<Capacity == 1024, RaggedTiny<PagedConfig, Threads>,
                                      FittedRagged<PagedConfig, Threads, Capacity>>;
    ku::launch_kernel(ku::KernelLaunchConfig{dim3(args.batch_size), dim3(Kernel::NUM_THREADS),
        sizeof(typename Kernel::SharedMemoryPlan), args.stream}, paged_short_kernel<Kernel>, args, pages, stride, bits);
}

template<uint32_t Capacity>
void launch_short_adaptive(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    if (args.batch_size <= 40)
        launch_short<Capacity, Capacity == 2048 ? 256 : 512>(args, pages, stride, bits);
    else
        launch_short<Capacity, Capacity <= 4096 ? 128 : 256>(args, pages, stride, bits);
}

__global__ void paged_radix_kernel(__grid_constant__ const TopkSelectArgs a,
                                   const int32_t *pages, uint64_t stride, uint32_t bits) {
    constexpr uint32_t T = 256, W = T / 32;
    const uint32_t row = blockIdx.x, t = threadIdx.x, w = t / 32, lane = t & 31;
    const uint32_t n = get_row_end<true>(a, row);
    int32_t *out = static_cast<int32_t*>(a.output_index) + uint64_t(row) * a.stride_output_index_batch;
    PageMap map{n ? pages + uint64_t(row) * stride : nullptr, bits};
    if (n <= a.topk) {
        for (uint32_t i = t; i < a.topk; i += T) out[i] = i < n ? map(i) : a.idx_oob_fill_value;
        return;
    }
    const uint16_t *scores = static_cast<const uint16_t*>(a.input) + uint64_t(row) * a.stride_input_batch;
    using Short = TopkSelectKernelBF16Short<PagedConfig, 4096, T>;
    __shared__ uint32_t hist[256], prefix, remaining, eq_base[W], out_base[W], next;
    if (!t) { prefix = 0; remaining = a.topk; next = 0; }
    for (int shift = 8; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        bool nan = false;
        for (uint32_t i = t; i < n; i += T) {
            const uint32_t raw = scores[i], key = Short::ordered_key(raw);
            if (shift == 8) nan |= (raw & 0x7fff) > 0x7f80;
            if (shift || (key >> 8) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
        }
        if (__syncthreads_or(nan)) {
            PagedBase::take_action_when_have_nan(a, row, map);
            return;
        }
        if (!t) {
            uint32_t rank = remaining;
            for (int b = 255; b >= 0; --b) {
                if (rank <= hist[b]) { prefix = (prefix << 8) | uint32_t(b); remaining = rank; break; }
                rank -= hist[b];
            }
        }
        __syncthreads();
    }
    const uint32_t pivot = prefix, below_lane = (1u << lane) - 1;
    for (uint32_t base = 0; base < n; base += T) {
        const uint32_t i = base + t, key = i < n ? Short::ordered_key(scores[i]) : 0;
        const uint32_t eq = __ballot_sync(0xffffffffu, i < n && key == pivot);
        if (!lane) eq_base[w] = __popc(eq);
        __syncthreads();
        if (!t) {
            uint32_t quota = remaining;
            for (uint32_t j = 0; j < W; ++j) { uint32_t cnt = eq_base[j]; eq_base[j] = quota; quota -= min(quota, cnt); }
            remaining = quota;
        }
        __syncthreads();
        bool take = i < n && (key > pivot || (key == pivot && __popc(eq & below_lane) < eq_base[w]));
        const uint32_t mask = __ballot_sync(0xffffffffu, take);
        if (!lane) out_base[w] = __popc(mask);
        __syncthreads();
        if (!t) {
            uint32_t used = next;
            for (uint32_t j = 0; j < W; ++j) { uint32_t cnt = out_base[j]; out_base[j] = used; used += cnt; }
            next = used;
        }
        __syncthreads();
        if (take) out[out_base[w] + __popc(mask & below_lane)] = map(i);
        __syncthreads();
    }
}

template<uint32_t Threads, bool Throughput = false>
void launch_sampled(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    using Kernel = TopkSelectKernelBF16SampledLong<PagedConfig, Threads, 2048,
                                                  4, Throughput ? 2048 : 4096, 1, Throughput ? 2 : 3,
                                                  true, true, Throughput, 1, 0, 128, true>;
    ku::launch_kernel(ku::KernelLaunchConfig{dim3(args.batch_size), dim3(Threads),
        sizeof(typename Kernel::SplitSharedMemoryPlan), args.stream}, paged_sampled_kernel<Kernel>, args, pages, stride, bits);
}

__device__ __forceinline__ uint32_t candidate_mask(uint4 values, uint32_t lower_pair) {
    const uint32_t words[4] = {values.x, values.y, values.z, values.w};
    uint32_t hits = 0;
    _Pragma("unroll")
    for (uint32_t w = 0; w < 4; ++w) {
        uint32_t pair;
        asm("{.reg .pred p,q; .reg .b32 a,b; ppu.setp.geu.bf16x2 p|q, %1,%2;"
            "ppu.selp.b32 a,%3,0,p; ppu.selp.b32 b,%4,0,q; ppu.or.b32 %0,a,b;}"
            : "=r"(pair) : "r"(words[w]), "r"(lower_pair), "r"(1u << (2*w)), "r"(2u << (2*w)));
        hits |= pair;
    }
    return hits;
}

template<uint32_t Threads>
__global__ __launch_bounds__(Threads, 16) void paged_compact_topk_kernel(
        __grid_constant__ const TopkSelectArgs args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    using Short = FittedRagged<PagedConfig, Threads, 8192, true>;
    using Sampler = TopkSelectKernelBF16SampledLong<PagedConfig, Threads, 1024>;
    constexpr uint32_t k = PagedConfig::max_topk, capacity = 2048, bins = 128;
    constexpr uint32_t rounds = 8192 / (8 * Threads), mask_words = (rounds + 3) / 4;
    constexpr uint32_t bins_per_lane = bins / 32;
    const uint32_t t = threadIdx.x, lane = t % 32, warp = t / 32, row = blockIdx.x;
    const uint32_t n = get_row_end<true>(args, row);
    const auto *scores = static_cast<const uint16_t*>(args.input) + uint64_t(row) * args.stride_input_batch;
    auto *out = static_cast<int32_t*>(args.output_index) + uint64_t(row) * args.stride_output_index_batch;
    const PageMap map{pages + uint64_t(row) * stride, bits};
    if (n <= k) {
        for (uint32_t i = t; i < k; i += Threads) out[i] = i < n ? map(i) : args.idx_oob_fill_value;
        return;
    }
    if (n <= 2048) return FittedRagged<PagedConfig, Threads, 2048, true>::topk_select_kernel_devfunc(args, row, map);
    if (n <= 4096) return FittedRagged<PagedConfig, Threads, 4096, true>::topk_select_kernel_devfunc(args, row, map);

    extern __shared__ __align__(16) char scratch[];
    auto &smem = *reinterpret_cast<typename Short::SharedMemoryPlan*>(scratch);
    auto *packed = reinterpret_cast<uint32_t*>(scratch);
    __shared__ uint32_t hist[bins], count, above, estimates[Threads / 32], pivot;
    if (t < bins) hist[t] = 0;
    if (!t) { count = 0; above = 0; }

    uint32_t sample = Short::ordered_key(__ldg(scores + t * n / Threads));
    _Pragma("unroll")
    for (uint32_t size = 2; size <= 32; size *= 2) {
        _Pragma("unroll")
        for (uint32_t step = size / 2; step; step /= 2) {
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, sample, step);
            sample = bool(lane & step) == bool(lane & size) ? min(peer, sample) : max(peer, sample);
        }
    }
    const uint32_t rank = min(32u, max(1u, (32 * 735u + n - 1) / n));
    if (lane == 32 - rank) estimates[warp] = sample;
    __syncthreads();
    if (!t) {
        uint32_t sum = 0;
        _Pragma("unroll")
        for (uint32_t w = 0; w < Threads / 32; ++w) sum += estimates[w];
        pivot = sum / (Threads / 32);
    }
    __syncthreads();
    const uint32_t lower = pivot;
    const uint32_t raw = lower < 0x8000u ? (~lower & 0xffffu) : (lower ^ 0x8000u);
    uint32_t masks[mask_words] = {}, hits = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < rounds; ++i) {
        const uint32_t base = (i * Threads + t) * 8;
        if (base < n) {
            uint32_t mask = candidate_mask(__ldg(reinterpret_cast<const uint4*>(scores + base)), raw * 0x10001u);
            mask &= (1u << min(8u, n - base)) - 1u;
            masks[i / 4] |= mask << (8 * (i % 4));
        }
    }
    _Pragma("unroll")
    for (uint32_t j = 0; j < mask_words; ++j) hits += __popc(masks[j]);
    uint32_t offset = Sampler::reserve_warp(&count, hits, lane);
    __syncthreads();
    if (count < k || count > capacity) return Short::topk_select_kernel_devfunc(args, row, map);

    bool has_nan = false;
    uint32_t high = 0;
    _Pragma("unroll")
    for (uint32_t j = 0; j < mask_words; ++j) {
        for (uint32_t m = masks[j]; m; m &= m - 1) {
            const uint32_t bit = __ffs(m) - 1, index = ((4 * j + bit / 8) * Threads + t) * 8 + bit % 8;
            const uint32_t value = __ldg(scores + index), key = Short::ordered_key(value);
            has_nan |= (value & 0x7fffu) > 0x7f80u;
            packed[offset++] = (key << 16) | index;
            if (key - lower < bins) atomicAdd(hist + (key - lower), 1u);
            else ++high;
        }
    }
    high = __reduce_add_sync(0xffffffffu, high);
    if (!lane && high) atomicAdd(&above, high);
    if (__syncthreads_or(has_nan)) {
        PagedBase::take_action_when_have_nan(args, row, map);
        return;
    }
    if (above >= k) return Short::topk_select_kernel_devfunc(args, row, map);
    if (t < 32) {
        uint32_t counts[bins_per_lane], sum = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < bins_per_lane; ++i) {
            counts[i] = hist[lane * bins_per_lane + i];
            sum += counts[i];
        }
        sum = above + warp_level_exclusive_suffix_sum(sum);
        _Pragma("unroll")
        for (int i = bins_per_lane - 1; i >= 0; --i) {
            if (sum < k && sum + counts[i] >= k) pivot = lower + lane * bins_per_lane + i;
            sum += counts[i];
        }
    }
    __syncthreads();
    const uint32_t threshold = pivot, total = count;
    uint32_t greater = 0, equal = 0, entries[capacity / Threads];
    _Pragma("unroll")
    for (uint32_t i = 0; i < capacity / Threads; ++i) {
        const uint32_t pos = t + i * Threads;
        entries[i] = pos < total ? packed[pos] : 0;
        greater += pos < total && (entries[i] >> 16) > threshold;
        equal += pos < total && (entries[i] >> 16) == threshold;
    }
    // The prefix workspace can overlap the candidate list once every lane has loaded its entries.
    if constexpr (sizeof(smem.workspace) < capacity * sizeof(uint32_t)) __syncthreads();
    auto selected = Short::compute_equal_quota_and_prefix(smem, greater, equal, k, warp, lane);
    _Pragma("unroll")
    for (uint32_t i = 0; i < capacity / Threads; ++i) {
        const uint32_t key = entries[i] >> 16;
        bool take_equal = t + i * Threads < total && key == threshold && selected.eq_quota;
        if (t + i * Threads < total && (key > threshold || take_equal))
            out[selected.start_pos++] = map(entries[i] & 0xffffu);
        selected.eq_quota -= take_equal;
    }
}

void launch_compact(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    constexpr uint32_t threads = 128;
    using Short = FittedRagged<PagedConfig, threads, 8192, true>;
    constexpr size_t scratch = std::max(sizeof(typename Short::SharedMemoryPlan), size_t(2048 * sizeof(uint32_t)));
    static_assert(scratch >= sizeof(typename FittedRagged<PagedConfig, threads, 2048, true>::SharedMemoryPlan));
    static_assert(scratch >= sizeof(typename FittedRagged<PagedConfig, threads, 4096, true>::SharedMemoryPlan));
    int device, units, active;
    KU_PPU_CHECK(hggcGetDevice(&device));
    KU_PPU_CHECK(hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device));
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, paged_compact_topk_kernel<threads>, threads, scratch));
    if (active <= 0 || args.batch_size < uint32_t(units * active))
        return launch_short_adaptive<8192>(args, pages, stride, bits);
    ku::launch_kernel(ku::KernelLaunchConfig{dim3(args.batch_size), dim3(threads), scratch, args.stream},
                      paged_compact_topk_kernel<threads>, args, pages, stride, bits);
}

using PagedPacked = PackedPersistent<PagedConfig>;

__launch_bounds__(PagedPacked::NUM_THREADS, 16)
__global__ void paged_persistent_topk_kernel(__grid_constant__ const TopkSelectArgs args,
                                            const int32_t *pages, uint64_t stride, uint32_t bits) {
    select_persistent_rows<PagedPacked>(args, [=](uint32_t row) {
        return PageMap{pages + uint64_t(row) * stride, bits};
    });
}

void launch_persistent(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    constexpr uint32_t size = sizeof(PagedPacked::SplitSharedMemoryPlan);
    int device, units, active;
    KU_PPU_CHECK(hggcGetDevice(&device));
    KU_PPU_CHECK(hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device));
    KU_PPU_CHECK(hggcFuncSetAttribute(paged_persistent_topk_kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, size));
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, paged_persistent_topk_kernel, 128, size));
    if (active <= 0) return launch_sampled<128, true>(args, pages, stride, bits);
    uint32_t blocks = min(args.batch_size, uint32_t(units * active));
    ku::launch_kernel(ku::KernelLaunchConfig{dim3(blocks), dim3(128), size, args.stream},
                      paged_persistent_topk_kernel, args, pages, stride, bits);
}

using PagedSplit = TopkSelectKernelBF16SampledLong<PagedConfig, 256, 4096, 4>;

__launch_bounds__(PagedSplit::NUM_THREADS, 1)
__global__ void paged_cooperative_topk_kernel(__grid_constant__ const TopkSelectArgs args,
                                              const int32_t *pages, uint64_t stride, uint32_t bits) {
    constexpr uint32_t capacity = PagedSplit::CANDIDATE_CAPACITY;
    const uint32_t row = blockIdx.x;
    auto *work = static_cast<uint32_t*>(args.ppu_workspace) +
                 uint64_t(row) * PPU_TOPK_SPLIT_COUNT * PPU_TOPK_SPLIT_WORKSPACE_SLOTS;
    auto *meta = work + blockIdx.y * PPU_TOPK_SPLIT_WORKSPACE_SLOTS + 2 * capacity;
    PagedSplit::filter_split_devfunc<true>(args);
    // Keep the first counts immutable while other splits publish their retry results.
    if (!threadIdx.x) meta[2] = meta[0] | (meta[1] << 31);
    cooperative_groups::this_grid().sync();
    __shared__ uint32_t retry;
    const uint32_t n = get_row_end<true>(args, row);
    if (threadIdx.x < 32) {
        uint32_t lane = threadIdx.x;
        uint32_t part = lane < args.ppu_split_count
            ? PagedSplit::workspace_load(work + lane * PPU_TOPK_SPLIT_WORKSPACE_SLOTS + 2 * capacity + 2) : 0;
        uint32_t total = __reduce_add_sync(0xffffffffu, part & 0x7fffffffu);
        bool has_nan = __any_sync(0xffffffffu, part >> 31);
        if (!lane) {
            retry = 0;
            if (!has_nan && n > PagedSplit::SPLIT_MIN_LENGTH && (total < args.topk || total > capacity)) {
                uint32_t rank = PagedSplit::split_sample_rank(args.topk, n);
                retry = total < args.topk ? min(PagedSplit::SAMPLE_SIZE, rank * 2)
                                          : max(1u, rank / 2);
            }
        }
    }
    __syncthreads();
    if (retry) PagedSplit::filter_split_devfunc<true>(args, retry);
    cooperative_groups::this_grid().sync();
    if (!blockIdx.y) PagedSplit::template topk_select_kernel_devfunc<true>(
        args, row, nullptr, PageMap{pages + uint64_t(row) * stride, bits});
}

void launch_cooperative(TopkSelectArgs args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    constexpr size_t size = sizeof(PagedSplit::SplitSharedMemoryPlan);
    auto kernel = paged_cooperative_topk_kernel;
    int device, units, active;
    KU_PPU_CHECK(hggcGetDevice(&device));
    KU_PPU_CHECK(hggcDeviceGetAttribute(&units, hggcDevAttrMultiProcessorCount, device));
    KU_PPU_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, size));
    KU_PPU_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, PagedSplit::NUM_THREADS, size));
    args.ppu_split_count = min(PPU_TOPK_SPLIT_COUNT, uint32_t(units * active) / args.batch_size);
    // When segment parallelism dominates, the scan needs the full cooperative grid.
    if (active > 1 && args.batch_size >= args.ppu_split_count) {
        const uint32_t rows = args.batch_size;
        const uint32_t min_splits = (uint32_t(units * (active - 1)) + rows - 1) / rows;
        constexpr uint32_t tile_elements = 65536;
        const uint32_t scan_splits = (args.vocab_size + tile_elements - 1) / tile_elements;
        args.ppu_split_count = min(args.ppu_split_count, max(min_splits, scan_splits));
    }
    if (args.ppu_split_count < 2) return launch_sampled<1024>(args, pages, stride, bits);
    void *params[] = {&args, &pages, &stride, &bits};
    KU_PPU_CHECK(hggcLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
        dim3(args.batch_size, args.ppu_split_count), dim3(PagedSplit::NUM_THREADS), params, size, args.stream));
}
}  // namespace

void run_paged_topk(const TopkSelectArgs &args, const int32_t *pages, uint64_t stride, uint32_t bits) {
    if (!can_use_paged_k512(args)) {
        ku::launch_kernel(ku::KernelLaunchConfig{dim3(args.batch_size), dim3(256), 0, args.stream},
                          paged_radix_kernel, args, pages, stride, bits);
        return;
    }
    if (args.ppu_workspace) return launch_cooperative(args, pages, stride, bits);

    const uint32_t width = args.vocab_size;
    const uint32_t rows = args.batch_size;
    if (width <= 1024) return launch_short<1024, 128>(args, pages, stride, bits);
    if (width <= 2048) return launch_short_adaptive<2048>(args, pages, stride, bits);
    if (width <= 4096) return launch_short_adaptive<4096>(args, pages, stride, bits);
    if (width <= 8192) {
        if (rows >= 4096) return launch_persistent(args, pages, stride, bits);
        if (rows >= 512 && width % 8 == 0) return launch_compact(args, pages, stride, bits);
        return launch_short_adaptive<8192>(args, pages, stride, bits);
    }
    if (width <= 16384) {
        if (rows >= 1024) return launch_persistent(args, pages, stride, bits);
        if (width <= 12288) return launch_short<12288, 256>(args, pages, stride, bits);
        return launch_short<16384, 512>(args, pages, stride, bits);
    }
    if (rows <= 16 && width >= 131072) return launch_sampled<1024>(args, pages, stride, bits);
    if (rows <= 128) return launch_sampled<512>(args, pages, stride, bits);
    if (rows >= 384 && width <= 65536) return launch_sampled<128, true>(args, pages, stride, bits);
    launch_sampled<256>(args, pages, stride, bits);
}
}  // namespace topk_select_bf16_normal
