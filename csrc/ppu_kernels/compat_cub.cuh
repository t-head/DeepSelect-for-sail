#pragma once

#if defined(__has_include) && __has_include(<sail/cub/block/block_radix_sort.cuh>)
#include <sail/cub/block/block_radix_sort.cuh>
#else
#include <cub/block/block_radix_sort.cuh>
namespace sail {
namespace cub = ::cub;
}
#endif
