#pragma once
#include "HardwareGeometry.h"
#include "nanite_webgpu/PageArenaPlan.h"
#include "Limits.h"
#include "nanite_webgpu/PageResidency.h"
#include "GpuDrivenGeometry.h"
#include "nanite_webgpu/DecodedGeometryPage.h"

namespace nanite_webgpu {
// Graphics-owner building block. Snapshots pin every mapped slot. As with existing
// HardwareGeometry, consumers MUST retain snapshots through actual queue completion.
// This class does not infer queue completion from a frame counter or CPU cut.
class GpuPageArena:public std::enable_shared_from_this<GpuPageArena> {
public:
    static std::shared_ptr<GpuPageArena> Create(WGPUDevice,WGPUQueue,
        std::shared_ptr<const cpu::PagedDirectory>,std::uint64_t deviceGeneration,
        std::uint64_t coarseBudget,std::uint64_t fineBudget,std::shared_ptr<const void> admission={},std::shared_ptr<const void> cpuOwner={},const math::Mat4& coordinateBasis=math::Mat4::identity());
    ~GpuPageArena();
    bool Ready()const;
    bool Failed()const;
    bool Stage(std::shared_ptr<const cpu::DecodedGeometryPage>);
    void RejectNextUploadForTesting(){Owner();rejectNextUpload=true;}
    void Pump(); // adopt only successful async upload scopes
    bool Evict(std::uint32_t); // future snapshots only; roots cannot be evicted
    bool Resident(std::uint32_t)const;
    bool UploadFailed(std::uint32_t id)const;
    std::shared_ptr<const HardwareGeometry> Snapshot(); // requires complete roots
    const GpuPageArenaPlan& Plan()const{return plan;}
    std::uint32_t ResidentPages()const;
    std::uint32_t RetiringSlots()const;
private:
    using Lease=PageSlotLease;
    struct Upload {std::shared_ptr<const Lease> lease;std::shared_ptr<const cpu::DecodedGeometryPage> page;
        std::shared_ptr<GpuAllocationStatus> status;};
    GpuPageArena()=default;
    void Owner()const;
    std::thread::id owner=std::this_thread::get_id();
    WGPUBuffer vertices=nullptr,indices=nullptr;
    WGPUDevice device=nullptr;WGPUQueue queue=nullptr;
    std::shared_ptr<const cpu::PagedDirectory> directory;
    std::shared_ptr<const void> admission;
    std::shared_ptr<const void> cpuOwner;
    std::shared_ptr<GpuAllocationStatus> allocation;
    std::unique_ptr<PageResidency> residency;
    std::vector<std::uint8_t> failedUploads;
    std::vector<Upload> uploads;
    math::Mat4 coordinateBasis=math::Mat4::identity();
    GpuPageArenaPlan plan;
    std::uint64_t deviceGeneration=0,snapshotGeneration=0;
    bool rejectNextUpload=false;
};
}
