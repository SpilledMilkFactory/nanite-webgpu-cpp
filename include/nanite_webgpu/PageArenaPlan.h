#pragma once
#include "GeometryPages.h"
#include "GpuFramePlan.h"
namespace nanite_webgpu {
struct GpuPageArenaPlan {
    std::uint32_t pinnedSlots=0,fineSlots=0,verticesPerSlot=0,indicesPerSlot=0;
    std::uint64_t vertexBytes=0,indexBytes=0,pinnedCapacity=0,fineCapacity=0,totalBytes=0;
};
GpuPageArenaPlan PlanGpuPageArena(const cpu::PagedDirectory&,const GraphicsLimits&,
    std::uint64_t coarseBudget,std::uint64_t fineBudget);

}
