#include "nanite_webgpu/PageArenaPlan.h"
#include "nanite_webgpu/HardwarePacking.h"
#include <stdexcept>
namespace nanite_webgpu {
namespace {void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}}
GpuPageArenaPlan PlanGpuPageArena(const cpu::PagedDirectory& d,const GraphicsLimits& limits,
    std::uint64_t coarseBudget,std::uint64_t fineBudget) {
    GpuPageArenaPlan p;std::uint32_t fine=0;
    for(const auto& e:d.Pages()){
        p.pinnedSlots+=e.Pinned();fine+=!e.Pinned();
        p.verticesPerSlot=std::max(p.verticesPerSlot,e.vertices);p.indicesPerSlot=std::max(p.indicesPerSlot,e.indices);
    }
    require(p.pinnedSlots && p.verticesPerSlot && p.indicesPerSlot,"page arena empty coarse coverage");
    const auto perSlot=std::uint64_t(p.verticesPerSlot)*sizeof(HardwareVertex)+std::uint64_t(p.indicesPerSlot)*4;
    p.pinnedCapacity=p.pinnedSlots*perSlot;
    require(coarseBudget<=(64ull<<20) && fineBudget<=(64ull<<20),"page arena coarse/fine budget");
    if(p.pinnedCapacity>coarseBudget)throw std::runtime_error("page arena coarse/fine budget: required pinned bytes="+std::to_string(p.pinnedCapacity)+", available="+std::to_string(coarseBudget));
    p.fineSlots=std::min<std::uint64_t>(fine,fineBudget/perSlot);p.fineCapacity=p.fineSlots*perSlot;
    const auto metadata=64+d.Source().Artifact().geometry->bundles.size()*64ull+d.Pages().size()*52ull;
    require(metadata<=(32ull<<20)/(p.fineSlots?2:1),"page arena traversal metadata/minimum snapshot budget");
    const auto count=std::uint64_t(p.pinnedSlots)+p.fineSlots;
    p.vertexBytes=count*p.verticesPerSlot*sizeof(HardwareVertex);p.indexBytes=count*p.indicesPerSlot*4;
    p.totalBytes=p.vertexBytes+p.indexBytes;
    require(p.totalBytes<=(64ull<<20) && limits.maxStorageBuffersPerShaderStage>=7,"page arena aggregate/binding limit");
    for(auto bytes:{p.vertexBytes,p.indexBytes})require(bytes && bytes<=limits.maxBufferSize && bytes<=limits.maxStorageBufferBindingSize,"page arena device buffer limit");
    require(count*p.verticesPerSlot<=UINT32_MAX && count*p.indicesPerSlot<=UINT32_MAX,"page arena addressability");return p;
}
}
