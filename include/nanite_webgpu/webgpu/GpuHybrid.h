#pragma once
#include "GpuDrivenGeometry.h"
#include "nanite_webgpu/HybridShaders.h"
#include <string>
#include <functional>

namespace nanite_webgpu {
struct HybridBatch {bool mirrored=false,doubleSided=false;};
// Experimental, disabled by default. The production owner must attach HybridFrame
// to its exact GpuDrivenFrame before encoding and retain it through WorkDone.
class GpuHybrid {
public:
    static std::shared_ptr<GpuHybrid> Create(WGPUDevice,WGPUBindGroupLayout material,
        WGPUBindGroupLayout shadow,WGPUTextureFormat color,WGPUTextureFormat depth,std::string_view pbr);
    ~GpuHybrid();
    bool Ready()const;bool Failed()const;
    WGPUBindGroupLayout computeLayout=nullptr,renderLayout=nullptr;
    WGPUComputePipeline clear=nullptr,raster=nullptr;
    WGPUComputePipeline compact=nullptr;
    WGPUComputePipeline compactBlocks=nullptr,compactEmit=nullptr;
    bool compactEnabled=false;
    std::array<WGPURenderPipeline,4> hardware{};
    WGPURenderPipeline resolve=nullptr;
    WGPURenderPipeline nativeResolve=nullptr;
private:
    std::thread::id owner=std::this_thread::get_id();
    std::shared_ptr<GpuAllocationStatus> state=std::make_shared<GpuAllocationStatus>();
};
class HybridFrame {
public:
    static std::uint64_t RequiredBytes(const GpuFramePlan&,std::uint32_t width,std::uint32_t height,bool compact);
    static std::shared_ptr<HybridFrame> Create(WGPUDevice,std::shared_ptr<GpuHybrid>,
        const std::shared_ptr<GpuDrivenFrame>&,std::uint32_t width,std::uint32_t height,std::shared_ptr<const void> budget);
    ~HybridFrame();
    bool Ready()const;bool Failed()const;
    bool Matches(const GpuDrivenFrame&,std::uint32_t width,std::uint32_t height)const;
    void Encode(WGPUQueue,WGPUCommandEncoder,const math::Mat4&,std::span<const HybridBatch>,const std::function<void(unsigned)>& marker={});
    void Draw(WGPURenderPassEncoder,std::uint32_t batch,bool doubleSided,bool mirrored);
    WGPUBuffer VisibilityForTesting()const{return visibility;} // Explicit post-submit diagnostics only.
    WGPUBuffer ParametersForTesting()const{return parameters;}
    WGPUBuffer HardwareWorkForTesting()const{return hardwareWork;}
    WGPUBuffer RecordsForTesting()const{return records;}
    const std::uint64_t bytes=0;
private:
    HybridFrame(std::uint64_t bytes):bytes(bytes){}
    std::thread::id owner=std::this_thread::get_id();
    std::weak_ptr<const GpuDrivenFrame> frameIdentity;
    std::shared_ptr<const void> budget;
    // Native bind groups themselves hold geometry resources; keep their exact
    // admission/snapshot owner too, without a cycle through GpuDrivenFrame.
    std::shared_ptr<const GpuDrivenGeometry> geometry;
    std::shared_ptr<GpuHybrid> program;
    GpuFramePlan plan;
    WGPUBuffer visibility=nullptr,parameters=nullptr,records=nullptr,hardwareWork=nullptr;
    std::vector<WGPUBindGroup> computeGroups,renderGroups;
    std::uint32_t width=0,height=0;
    std::shared_ptr<GpuAllocationStatus> state=std::make_shared<GpuAllocationStatus>();
};
}
