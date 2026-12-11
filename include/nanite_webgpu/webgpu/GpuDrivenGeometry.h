#include "nanite_webgpu/webgpu/Backend.h"
#pragma once
#include "nanite_webgpu/GpuFramePlan.h"
#include "HardwareGeometry.h"
#include <array>
#include <atomic>
#include <functional>

namespace nanite_webgpu {
class OcclusionFrame;
class HybridFrame;
WGPUBindGroupLayout CreateGpuPullingLayout(WGPUDevice);
struct GpuAllocationStatus {std::atomic<unsigned> completed=0;std::atomic<bool> failed=false;};
// Low-level owner-only encoding building block. Consumers must retain BOTH this
// immutable object and each frame through consuming queue completion.
class GpuDrivenGeometry {
public:
    static std::shared_ptr<GpuDrivenGeometry> Create(WGPUDevice,WGPUQueue,
        std::shared_ptr<const HardwareGeometry>);
    ~GpuDrivenGeometry();
    GpuDrivenGeometry(const GpuDrivenGeometry&)=delete;
    GpuHierarchyPacking packing;
    std::shared_ptr<const HardwareGeometry> source;
    WGPUBuffer metadata=nullptr;
    WGPUBindGroupLayout computeLayout=nullptr,pullingLayout=nullptr;
    WGPUComputePipeline selectPipeline=nullptr,prefixPipeline=nullptr,emitPipeline=nullptr;
    WGPUComputePipeline parallelEmitPipeline=nullptr;
    bool parallelEmission=false;
    std::uint64_t bytes=0;
    bool AllocationReady() const {return allocation->completed.load(std::memory_order_acquire)==ErrorScopeCount && !allocation->failed.load();}
    bool AllocationFailed() const {return allocation->failed.load();}
private:
    GpuDrivenGeometry()=default;
    std::thread::id owner=std::this_thread::get_id();
    std::shared_ptr<GpuAllocationStatus> allocation;
};
class GpuDrivenFrame {
public:
    static std::shared_ptr<GpuDrivenFrame> Create(WGPUDevice,const GpuFramePlan&,
        std::shared_ptr<const GpuDrivenGeometry>);
    ~GpuDrivenFrame();
    GpuDrivenFrame(const GpuDrivenFrame&)=delete;
    // Upload/encode ONLY on a fresh or GPU-completed frame generation. No maps,
    // queue waits or CPU hierarchy selection occur here.
    void Encode(WGPUQueue,WGPUCommandEncoder,std::span<const GpuSelectionInstance>,
                std::span<const std::uint32_t> mapping,
                const std::function<void(unsigned)>& diagnosticMarker={});
    bool AllocationReady() const;
    bool AllocationFailed() const;
    GpuFramePlan plan;
    std::vector<std::uint64_t> instanceIds; // Captured diagnostic identities, never GPU pointers.
    std::shared_ptr<const GpuDrivenGeometry> geometry;
    WGPUBuffer instances=nullptr,mappings=nullptr,selected=nullptr,references=nullptr,arguments=nullptr,configuration=nullptr;
    WGPUBindGroup computeBindings=nullptr,pullingBindings=nullptr;
    // Exact optional current-view textures/masks consumed with this generation.
    // Retained by the existing queue-completion frame lease, never by a raw view.
    std::shared_ptr<OcclusionFrame> occlusion;
    std::shared_ptr<HybridFrame> hybrid; // Exact last-consumer WorkDone lease; never serialized.
    bool hybridActive=false;
private:
    friend class GpuFramePool;
    // Only the runtime's queue-completion owner may recycle a generation.
    void ReuseAfterCompletion(){encoded=false;occlusion.reset();hybridActive=false;}
    GpuDrivenFrame()=default;
    std::thread::id owner=std::this_thread::get_id();
    bool encoded=false;
    bool parallelEmission=false;
    std::shared_ptr<GpuAllocationStatus> allocation;
};
}
