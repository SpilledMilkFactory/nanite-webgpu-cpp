#pragma once
#include "GpuFramePlan.h"
#include "HardwarePacking.h"
namespace nanite_webgpu {
std::vector<std::uint32_t> PackGpuMetadata(const GpuHierarchyPacking&,std::span<const HardwareRange>,
 std::span<const GpuPageMapping>,std::uint64_t generation,std::uint64_t vertexCount,std::uint64_t indexCount,const GraphicsLimits&);
}
