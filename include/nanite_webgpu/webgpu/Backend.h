#pragma once
#include <array>
#include <webgpu/webgpu.h>
namespace nanite_webgpu {
// Pinned wgpu-native rejects Internal scopes. Its internal/device failures remain
// uncaptured errors/device-loss notifications and must fault the consumer.
#ifdef NANITE_WEBGPU_WGPU
inline constexpr std::array ErrorFilters{WGPUErrorFilter_Validation,WGPUErrorFilter_OutOfMemory};
#else
inline constexpr std::array ErrorFilters{WGPUErrorFilter_Validation,WGPUErrorFilter_OutOfMemory,WGPUErrorFilter_Internal};
#endif
inline constexpr unsigned ErrorScopeCount=ErrorFilters.size();
}
