#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuRasterPipelines.h"
#include "nanite_webgpu/GpuDrivenShaders.h"
#include <stdexcept>
#include <cstdlib>

namespace nanite_webgpu {
std::shared_ptr<GpuRasterPipelines> GpuRasterPipelines::Create(WGPUDevice device,WGPUBindGroupLayout frame,
    WGPUBindGroupLayout shadows,WGPUTextureFormat color,WGPUTextureFormat depth,std::string_view pbr) {
    WGPULimits limits{};
    if(wgpuDeviceGetLimits(device,&limits)!=WGPUStatus_Success || limits.maxBindGroups<4 || limits.maxStorageBuffersPerShaderStage<3)
        throw std::runtime_error("GPU raster pipeline binding limits");
    auto result=std::make_shared<GpuRasterPipelines>();
    const std::string code=std::string(pbr)+std::string(GpuPullingShader);
    std::array<std::unique_ptr<std::shared_ptr<GpuAllocationStatus>>,ErrorScopeCount> callbacks;
    for(auto& callback:callbacks)callback=std::make_unique<std::shared_ptr<GpuAllocationStatus>>(result->state);
    for(auto filter:ErrorFilters)wgpuDevicePushErrorScope(device,filter);
    WGPUShaderSourceWGSL source{};source.chain.sType=WGPUSType_ShaderSourceWGSL;source.code={code.data(),code.size()};
    WGPUShaderModuleDescriptor module{};module.nextInChain=&source.chain;const auto shader=wgpuDeviceCreateShaderModule(device,&module);
    WGPUBindGroupLayoutDescriptor emptyDescriptor{};const auto empty=wgpuDeviceCreateBindGroupLayout(device,&emptyDescriptor);
    const auto pulling=CreateGpuPullingLayout(device);const WGPUBindGroupLayout groups[]={frame,shadows,empty,pulling};
    WGPUPipelineLayoutDescriptor layoutDescriptor{};layoutDescriptor.bindGroupLayoutCount=4;layoutDescriptor.bindGroupLayouts=groups;
    const auto layout=wgpuDeviceCreatePipelineLayout(device,&layoutDescriptor);
    WGPUColorTargetState target{};target.format=color;target.writeMask=WGPUColorWriteMask_All;
    WGPUFragmentState fragment{};fragment.module=shader;fragment.entryPoint={"fragment_shader_main",20};fragment.targetCount=1;fragment.targets=&target;
    WGPUDepthStencilState depthState{};depthState.format=depth;depthState.depthWriteEnabled=WGPUOptionalBool_True;depthState.depthCompare=WGPUCompareFunction_Less;
    WGPURenderPipelineDescriptor descriptor{};descriptor.layout=layout;descriptor.vertex.module=shader;descriptor.vertex.entryPoint={"vg_vertex",9};
    descriptor.fragment=&fragment;descriptor.depthStencil=&depthState;descriptor.primitive.topology=WGPUPrimitiveTopology_TriangleList;
    descriptor.multisample.count=1;descriptor.multisample.mask=~0u;
    for(unsigned sided=0;sided<2;sided++)for(unsigned mirrored=0;mirrored<2;mirrored++) {
        descriptor.primitive.cullMode=sided?WGPUCullMode_None:WGPUCullMode_Back;
        descriptor.primitive.frontFace=mirrored?WGPUFrontFace_CW:WGPUFrontFace_CCW;
        result->pipelines[sided*2+mirrored]=wgpuDeviceCreateRenderPipeline(device,&descriptor);
        if(!result->pipelines[sided*2+mirrored])result->state->failed.store(true);
    }
    if(layout)wgpuPipelineLayoutRelease(layout);if(pulling)wgpuBindGroupLayoutRelease(pulling);
    if(empty)wgpuBindGroupLayoutRelease(empty);if(shader)wgpuShaderModuleRelease(shader);
    for(unsigned n=0;n<ErrorScopeCount;n++) {
        WGPUPopErrorScopeCallbackInfo callback{};
        callback.mode=WGPUCallbackMode_AllowProcessEvents;callback.userdata1=callbacks[n].release();
        callback.callback=[](WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView,void* data,void*) {
            auto* flag=static_cast<std::shared_ptr<GpuAllocationStatus>*>(data);
            if(status!=WGPUPopErrorScopeStatus_Success || type!=WGPUErrorType_NoError)(*flag)->failed.store(true);
            (*flag)->completed.fetch_add(1,std::memory_order_release);delete flag;
        };wgpuDevicePopErrorScope(device,callback);
    }
    return result;
}
GpuRasterPipelines::~GpuRasterPipelines(){if(std::this_thread::get_id()!=owner)std::terminate();for(auto p:pipelines)if(p)wgpuRenderPipelineRelease(p);}
WGPURenderPipeline GpuRasterPipelines::Get(bool sided,bool mirrored) const {
    if(std::this_thread::get_id()!=owner || !Ready())throw std::runtime_error("GPU raster family not ready on owner");
    return pipelines[unsigned(sided)*2+unsigned(mirrored)];
}
}
