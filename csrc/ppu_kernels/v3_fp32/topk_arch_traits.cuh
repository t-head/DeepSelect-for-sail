#pragma once

#include <cassert>
#include <cstdint>

namespace topk_select_fp32 {

struct DeviceArchTraits {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    static constexpr unsigned kArchCode = 150;
    static constexpr bool kUseSwizzledSmem = true;
    static constexpr bool kEnforceMinBlocks2 = true;
#else
    static constexpr unsigned kArchCode = 0;
    static constexpr bool kUseSwizzledSmem = false;
    static constexpr bool kEnforceMinBlocks2 = false;
#endif
};

__device__ inline bool valid_row_length(int end, uint32_t width) {
    if (end >= 0 && uint32_t(end) <= width) return true;
    if (threadIdx.x == 0) assert(false && "DeepSelect PPU: end must be in [0, vocab_size]");
    return false;
}

struct RowLengthWindow {
    uint32_t min_inclusive;
    uint32_t max_inclusive;

    static constexpr RowLengthWindow all() { return {0, UINT32_MAX}; }
    static constexpr RowLengthWindow up_to(uint32_t cut) { return {0, cut}; }
    static constexpr RowLengthWindow above(uint32_t cut) {
        return cut == UINT32_MAX ? RowLengthWindow{1, 0} : RowLengthWindow{cut + 1, UINT32_MAX};
    }

    static constexpr uint32_t packed_short(uint32_t first, uint32_t last) {
        return first | (last << 16);
    }

    __device__ static constexpr RowLengthWindow unpack_short(uint32_t bounds) {
        return {bounds & 0xffffu, bounds >> 16};
    }

    __host__ __device__ constexpr bool contains(uint32_t length) const {
        return length >= min_inclusive && length <= max_inclusive;
    }
};


#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
#define PPU_FP32_LAUNCH_BOUNDS(threads, blocks) __launch_bounds__(threads, blocks)
#else
#define PPU_FP32_LAUNCH_BOUNDS(threads, blocks) __launch_bounds__(threads)
#endif

struct BoundedRegisterSpec {
    uint32_t capacity = 8192;
    uint32_t threads = 256;
    bool skip_long = false;
    bool fixed_steps = false;
    bool pipeline = false;
    bool merge_partial = false;
    bool write_partial = false;
    bool single_tail = false;
    bool raw_low_wave = false;
    bool group_short = false;
};

struct SampleCollectSpec {
    uint32_t threads = 512;
    bool filter_short = false;
    uint32_t max_samples = 8192;
};

struct ExactShortSpec {
    uint32_t threads = 128;
};

struct ExactLongSpec {
    uint32_t threads = 256;
};

struct PublicRowSpec {
    uint32_t max_topk;
    uint32_t threads;
    uint32_t elements_per_round;
    uint32_t init_elements;
    uint32_t reconstruct_threshold;
    bool allow_split = false;
};

inline constexpr PublicRowSpec kPublicSmall512T{
    .max_topk = 512, .threads = 512, .elements_per_round = 4096,
    .init_elements = 4096, .reconstruct_threshold = 1024, .allow_split = true};
inline constexpr PublicRowSpec kPublicLarge512T{
    .max_topk = 1024, .threads = 512, .elements_per_round = 4096,
    .init_elements = 4096, .reconstruct_threshold = 1024, .allow_split = true};
inline constexpr PublicRowSpec kPublicCompact256T{
    .max_topk = 1024, .threads = 256, .elements_per_round = 2048,
    .init_elements = 2048, .reconstruct_threshold = 2048, .allow_split = false};
inline constexpr PublicRowSpec kPublicK2048_512T{
    .max_topk = 2048, .threads = 512, .elements_per_round = 2048,
    .init_elements = 4096, .reconstruct_threshold = 2048, .allow_split = false};
inline constexpr PublicRowSpec kPublicK4096_256T{
    .max_topk = 4096, .threads = 256, .elements_per_round = 1024,
    .init_elements = 4096, .reconstruct_threshold = 4096, .allow_split = false};

}  // namespace topk_select_fp32
