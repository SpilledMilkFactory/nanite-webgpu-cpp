#pragma once
#include "GpuDrivenGeometry.h"
namespace nanite_webgpu {
struct GpuPageRequestIdentity {
    std::uint64_t project=0,source=0,device=0,frame=0,mapping=0;
    cpu::Digest directory{};
    bool operator==(const GpuPageRequestIdentity&)const=default;
};
struct GpuPageRequestResult {
    GpuPageRequestIdentity identity;
    std::vector<std::uint32_t> pages;
    std::uint32_t overflowInstances=0,limitedBundles=0;
    bool failed=false;
};
// Single bounded delayed readback, not a per-frame wait. Runtime coordination must
// cap the number of outstanding objects. Encode is optional to the drawing chain.
class GpuPageRequests {
public:
    static constexpr std::uint64_t ByteLimit=2ull<<20;
    static std::shared_ptr<GpuPageRequests> Create(WGPUDevice,const GpuFramePlan&);
    ~GpuPageRequests();
    bool AllocationReady()const;
    bool AllocationFailed()const;
    bool Matches(const GpuFramePlan& p)const {Owner();return p.instances==plan.instances &&
        p.selectionStride==plan.selectionStride && p.requestCapacity==plan.requestCapacity;}
    void Encode(WGPUCommandEncoder,std::shared_ptr<const GpuDrivenFrame>,GpuPageRequestIdentity);
    void Submitted();
    bool Ready()const;
    std::uint64_t Bytes()const{Owner();return bytes;}
    GpuPageRequestResult Resolve();
private:
    friend class HardwareRuntime;
    GpuPageRequests()=default;
    void Owner()const;
    struct MapState {std::atomic<bool> done=false,success=false;};
    std::shared_ptr<MapState> map=std::make_shared<MapState>();
    std::shared_ptr<GpuAllocationStatus> allocation=std::make_shared<GpuAllocationStatus>();
    std::shared_ptr<const GpuDrivenFrame> frame;
    GpuPageRequestIdentity identity;
    GpuFramePlan plan;
    WGPUBuffer staging=nullptr;
    std::uint64_t bytes=0;
    bool submitted=false,resolved=false;
    std::thread::id owner=std::this_thread::get_id();
};
}
