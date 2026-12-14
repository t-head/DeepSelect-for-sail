#pragma once

#include <kerutils/device/device.cuh>

namespace topk_arch {

struct DeviceArchTraits {
    static constexpr unsigned kArchCode = ku::kDeviceArch;
    static constexpr bool kUseAiuTileSwizzle = kArchCode != 100;
    static constexpr bool kUseSwizzledSmem = kArchCode == 150;

    static constexpr unsigned resident_blocks(unsigned ppu10, unsigned ppu15) {
        return kArchCode == 100 ? ppu10 : ppu15;
    }
};

}  // namespace topk_arch

// Only the attribute may depend on the device pass. Keep kernel types invariant.
#define PPU_DETAIL_RESIDENT(threads, p10, p15) \
    __launch_bounds__(threads, ::topk_arch::DeviceArchTraits::resident_blocks(p10, p15))

// The 810E FP32 defaults have no minimum block count. A literal zero must
// omit the second argument, including on compilers that reject a zero bound.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
#define PPU_DETAIL_NO_MIN(threads, p10, p15) __launch_bounds__(threads)
#define PPU_DETAIL_ZERO_0 , PPU_DETAIL_NO_MIN
#define PPU_DETAIL_SELECT_IMPL(ignored, mode, ...) mode
#define PPU_DETAIL_SELECT(token) PPU_DETAIL_SELECT_IMPL(token, PPU_DETAIL_RESIDENT)
#define PPU_LAUNCH_BOUNDS(threads, p10, p15) \
    PPU_DETAIL_SELECT(PPU_DETAIL_ZERO_##p10)(threads, p10, p15)
#else
#define PPU_LAUNCH_BOUNDS(threads, p10, p15) PPU_DETAIL_RESIDENT(threads, p10, p15)
#endif
