#pragma once

#include <kerutils/device/device.cuh>

namespace topk_arch {

struct DeviceArchTraits {
    static constexpr unsigned kArchCode = ku::kDeviceArch;
    static constexpr bool kUseAiuTileSwizzle = kArchCode != 100;
    static constexpr bool kUseSwizzledSmem = kArchCode == 150;
};

}  // namespace topk_arch

// Only the attribute may depend on the device pass. Keep kernel types invariant.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
#define PPU_LAUNCH_BOUNDS(threads, p10, p15) __launch_bounds__(threads, p10)
// FP32 on 810E has no minimum block count. Omit the argument instead of passing zero.
#define PPU_FP32_LAUNCH_BOUNDS(threads, blocks) __launch_bounds__(threads)
#else
#define PPU_LAUNCH_BOUNDS(threads, p10, p15) __launch_bounds__(threads, p15)
#define PPU_FP32_LAUNCH_BOUNDS(threads, blocks) __launch_bounds__(threads, blocks)
#endif
