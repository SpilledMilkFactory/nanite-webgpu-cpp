#pragma once
#include "GpuDrivenGeometry.h"
#include "nanite_webgpu/OcclusionMath.h"
#include <functional>

namespace nanite_webgpu {
struct OcclusionDraw {
    std::shared_ptr<GpuDrivenFrame> frame;
    std::uint32_t batch=0;
    bool doubleSided=false,mirrored=false;
};
// No temporal visibility is authoritative: every execution starts with a clear
// current-view target and reconsiders the entire M4 selected cut.
class GpuOcclusion {
public:
    static std::shared_ptr<GpuOcclusion> Create(WGPUDevice,WGPUBindGroupLayout selection);
    ~GpuOcclusion();
    bool Ready() const;
    bool Failed() const;
    WGPUBindGroupLayout pulling=nullptr,view=nullptr,reduction=nullptr,classification=nullptr;
    WGPUComputePipeline reduce=nullptr,classify=nullptr,emit=nullptr;
    WGPUComputePipeline chooseOccluders=nullptr,emitOccluders=nullptr;
    std::array<WGPURenderPipeline,4> depth{};
private:
    std::shared_ptr<GpuAllocationStatus> state=std::make_shared<GpuAllocationStatus>();
    std::thread::id owner=std::this_thread::get_id();
};
class OcclusionFrame {
public:
    static std::uint64_t EstimateBytes(const OcclusionLayout&,std::span<const std::shared_ptr<GpuDrivenFrame>>);
    static std::shared_ptr<OcclusionFrame> Create(WGPUDevice,std::shared_ptr<GpuOcclusion>,
        std::span<const std::shared_ptr<GpuDrivenFrame>>,const OcclusionLayout&);
    ~OcclusionFrame();
    bool Ready() const;
    bool Failed() const;
    bool Matches(std::span<const std::shared_ptr<GpuDrivenFrame>>,const OcclusionLayout&) const;
    WGPUBuffer MaskFor(const GpuDrivenFrame&) const;
    // Called once per unconsumed generation. Reuse requires exclusive pool
    // ownership: frame/submission leases must first have released this object.
    void Encode(WGPUQueue,WGPUCommandEncoder,const math::Mat4&,std::span<const OcclusionDraw>,
        const std::function<void(unsigned)>& marker={});
    void BuildPyramid(WGPUCommandEncoder); // Also used by actual GPU reduction tests.
    OcclusionLayout layout;
    std::uint64_t bytes=0;
    std::uint32_t depthDrawSlots=0; // CPU-known batch slots, not nonempty GPU draws.
    WGPUTexture pyramid=nullptr,depth=nullptr;
    std::vector<WGPUTextureView> mips;
    WGPUTextureView sampled=nullptr,depthView=nullptr;
    std::vector<WGPUBuffer> masks;
private:
    std::shared_ptr<GpuAllocationStatus> state=std::make_shared<GpuAllocationStatus>();
    std::shared_ptr<GpuOcclusion> program;
    std::vector<std::weak_ptr<GpuDrivenFrame>> identities;
    std::vector<WGPUBindGroup> pullingBindings,classifyBindings,reduceBindings;
    WGPUBuffer camera=nullptr;WGPUBindGroup cameraBinding=nullptr;
    std::thread::id owner=std::this_thread::get_id();
};
}
