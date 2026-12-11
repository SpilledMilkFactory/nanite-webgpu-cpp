#pragma once
#include "nanite_webgpu/GpuFramePlan.h"
#include <webgpu/webgpu.h>
namespace nanite_webgpu {
inline GraphicsLimits CaptureGraphicsLimits(const WGPULimits& l) {
 return {l.maxBufferSize,l.maxStorageBufferBindingSize,l.maxStorageBuffersPerShaderStage,l.maxBindGroups,
 l.maxComputeInvocationsPerWorkgroup,l.maxComputeWorkgroupSizeX,l.maxComputeWorkgroupsPerDimension};
}
}
