#pragma once

#if defined(__has_include) && __has_include(<sail/cooperative_groups.h>)
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
namespace sail {
namespace cooperative_groups = ::cooperative_groups;
}
#endif
