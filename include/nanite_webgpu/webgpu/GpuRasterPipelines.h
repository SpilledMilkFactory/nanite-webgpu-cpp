#include "nanite_webgpu/webgpu/Backend.h"
#pragma once
#include "GpuDrivenGeometry.h"
#include "GpuHybrid.h"
#include <string_view>
#include <optional>

namespace nanite_webgpu {
// Device-lifetime family. Created only at explicit GPU-mode activation, never
// ordinary conventional startup or per-frame command preparation.
class GpuRasterPipelines {
public:
    static std::shared_ptr<GpuRasterPipelines> Create(WGPUDevice,WGPUBindGroupLayout frame,
        WGPUBindGroupLayout shadows,WGPUTextureFormat color,WGPUTextureFormat depth,std::string_view pbr);
    ~GpuRasterPipelines();
    bool Ready() const {return state->completed.load(std::memory_order_acquire)==ErrorScopeCount && !state->failed.load();}
    bool Failed() const {return state->failed.load();}
    WGPURenderPipeline Get(bool doubleSided,bool mirrored) const;
private:
    std::array<WGPURenderPipeline,4> pipelines{};
    std::shared_ptr<GpuAllocationStatus> state=std::make_shared<GpuAllocationStatus>();
    std::thread::id owner=std::this_thread::get_id();
};
}
