#include "nanite_webgpu/GpuFramePlan.h"
#include <stdexcept>
namespace nanite_webgpu {
namespace {void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}}
GpuFramePlan PlanGpuFrame(const GpuHierarchyPacking& h,std::uint32_t instances,
    std::span<const std::uint32_t> mapping,std::uint32_t batches,const GraphicsLimits& limits,std::uint64_t budget,std::uint32_t requestCapacity) {
    require(instances && instances<=4096 && batches && batches<=1024,"GPU frame instance/batch admission");
    const auto primitives=h.capacity.primitiveIndices.size();
    require(primitives && primitives<=1024 && mapping.size()==std::uint64_t(instances)*primitives,"GPU material mapping shape");
    require(h.capacity.bundles && h.capacity.bundles<=262144,"GPU selection capacity");
    require(mapping.size()<=8000000ull/batches && h.bundles.size()<=4000000ull/instances,
        "GPU traversal/prefix work budget");
    require(limits.maxStorageBuffersPerShaderStage>=7 && limits.maxBindGroups>=4 &&
        limits.maxComputeInvocationsPerWorkgroup>=64 && limits.maxComputeWorkgroupSizeX>=64 &&
        (instances+63)/64<=limits.maxComputeWorkgroupsPerDimension &&
        (batches+63)/64<=limits.maxComputeWorkgroupsPerDimension,"GPU compute/binding limits");
    GpuFramePlan p;p.instances=instances;p.primitives=primitives;p.batches=batches;
    require(requestCapacity<=64,"GPU page request capacity");p.requestCapacity=requestCapacity;
    p.selectionStride=4+2*h.capacity.bundles+(requestCapacity?4+requestCapacity:0);p.reservations.resize(batches);
    for(std::size_t i=0;i<mapping.size();++i) {
        require(mapping[i]<batches,"GPU invalid material batch");auto& b=p.reservations[mapping[i]];
        const auto n=h.capacity.primitiveIndices[i%primitives];
        require(n<=UINT32_MAX-b.capacity,"GPU batch capacity arithmetic");b.capacity+=n;
    }
    std::uint64_t total=0;
    for(auto& b:p.reservations){require(b.capacity<=UINT32_MAX-total,"GPU indirect vertex addressability");b.firstVertex=total;total+=b.capacity;}
    p.instanceBytes=std::uint64_t(instances)*sizeof(GpuSelectionInstance);
    p.mappingBytes=(mapping.size()+batches)*16ull;p.selectionBytes=std::uint64_t(instances)*p.selectionStride*4;
    p.referenceBytes=std::max(16ull,total*16ull);p.indirectBytes=batches*16ull;
    for(auto bytes:{p.instanceBytes,p.mappingBytes,p.selectionBytes,p.referenceBytes,p.indirectBytes}) {
        require(bytes && bytes<=limits.maxBufferSize && bytes<=limits.maxStorageBufferBindingSize,"GPU frame buffer/binding limit");
        require(bytes<=budget-p.totalBytes,"GPU aggregate transient budget");p.totalBytes+=bytes;
    }
    require(16<=budget-p.totalBytes,"GPU configuration budget");p.totalBytes+=16;
    return p;
}
}
