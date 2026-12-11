#pragma once
#include "GpuHierarchy.h"
namespace nanite_webgpu {
// Capability snapshot supplied by a direct frontend or generic graphics owner.
struct GraphicsLimits {
 std::uint64_t maxBufferSize=0,maxStorageBufferBindingSize=0;
 std::uint32_t maxStorageBuffersPerShaderStage=0,maxBindGroups=0,
 maxComputeInvocationsPerWorkgroup=0,maxComputeWorkgroupSizeX=0,maxComputeWorkgroupsPerDimension=0;
};
struct GpuBatchReservation { std::uint32_t firstVertex=0,capacity=0; };
struct GpuFramePlan {
    std::uint32_t instances=0,primitives=0,batches=0,selectionStride=0,requestCapacity=0;
    std::uint64_t instanceBytes=0,mappingBytes=0,selectionBytes=0,referenceBytes=0,indirectBytes=0,totalBytes=0;
    std::vector<GpuBatchReservation> reservations;
};
// mapping is instance-major, primitive-minor. Batch IDs are supplied from known
// compatible source/material/pipeline bindings, not from a selected geometry list.
GpuFramePlan PlanGpuFrame(const GpuHierarchyPacking&,std::uint32_t instances,
    std::span<const std::uint32_t> mapping,std::uint32_t batches,const GraphicsLimits&,
    std::uint64_t byteBudget=64ull<<20,std::uint32_t requestCapacity=0);

}
