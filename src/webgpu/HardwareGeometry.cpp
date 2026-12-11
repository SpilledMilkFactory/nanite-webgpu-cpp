#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/HardwareGeometry.h"
#include "nanite_webgpu/TransformConventions.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <atomic>
#include <chrono>

namespace nanite_webgpu {
std::shared_ptr<const HardwareGeometry> HardwareGeometry::Upload(WGPUInstance instance,WGPUDevice device,WGPUQueue queue,
    const cpu::GeometryArtifact& artifact,std::uint64_t budget,std::uint64_t generation,std::shared_ptr<const void> cpuRevisionOwner,const math::Mat4& coordinateBasis) {
    if(!device || !queue) throw std::runtime_error("missing graphics device");
    WGPULimits limits{};
    if(wgpuDeviceGetLimits(device,&limits)!=WGPUStatus_Success) throw std::runtime_error("geometry device limits unavailable");
    const auto packed=PackHardwareGeometry(artifact,std::min(budget,limits.maxBufferSize),coordinateBasis);
    const auto vertexBytes=packed.vertices.size()*sizeof(HardwareVertex),indexBytes=packed.indices.size()*4;
    if(!vertexBytes || !indexBytes || vertexBytes>limits.maxBufferSize || indexBytes>limits.maxBufferSize ||
       limits.maxVertexBufferArrayStride<sizeof(HardwareVertex)) throw std::runtime_error("geometry buffer limits");
    auto revision=std::shared_ptr<HardwareGeometry>(new HardwareGeometry);
    revision->cpuOwner=std::move(cpuRevisionOwner);
    revision->bytes=vertexBytes+indexBytes;revision->deviceGeneration=generation;
    revision->ranges=packed.ranges;revision->sourceToRender=packed.sourceToRender;
    revision->hierarchy=artifact.geometry;revision->identity=artifact.key;
    struct Scope {std::atomic<bool> done=false;bool failed=true;};
    std::array<std::shared_ptr<Scope>,ErrorScopeCount> scopes;
    std::array<std::shared_ptr<Scope>*,ErrorScopeCount> callbacks{};
    for(unsigned i=0;i<ErrorScopeCount;++i){scopes[i]=std::make_shared<Scope>();callbacks[i]=new std::shared_ptr<Scope>(scopes[i]);}
    for(auto type:ErrorFilters)wgpuDevicePushErrorScope(device,type);
    WGPUBufferDescriptor descriptor{};descriptor.size=vertexBytes;
    descriptor.usage=WGPUBufferUsage_Vertex|WGPUBufferUsage_CopyDst|WGPUBufferUsage_Storage;
    revision->vertices=wgpuDeviceCreateBuffer(device,&descriptor);
    descriptor.size=indexBytes;descriptor.usage=WGPUBufferUsage_Index|WGPUBufferUsage_CopyDst|WGPUBufferUsage_Storage;
    revision->indices=wgpuDeviceCreateBuffer(device,&descriptor);
    if(revision->vertices && revision->indices) {
        wgpuQueueWriteBuffer(queue,revision->vertices,0,packed.vertices.data(),vertexBytes);
        wgpuQueueWriteBuffer(queue,revision->indices,0,packed.indices.data(),indexBytes);
    }
    for(unsigned i=0;i<ErrorScopeCount;++i) {
        WGPUPopErrorScopeCallbackInfo callback{};callback.mode=WGPUCallbackMode_AllowProcessEvents;
        callback.callback=[](WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView,void* p,void*) {
            auto* lease=static_cast<std::shared_ptr<Scope>*>(p);
            (*lease)->failed=status!=WGPUPopErrorScopeStatus_Success || type!=WGPUErrorType_NoError;
            (*lease)->done.store(true,std::memory_order_release);delete lease;
        };callback.userdata1=callbacks[i];wgpuDevicePopErrorScope(device,callback);
    }
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    for(const auto& scope:scopes) {
        while(!scope->done.load(std::memory_order_acquire) && std::chrono::steady_clock::now()<deadline)wgpuInstanceProcessEvents(instance);
        if(!scope->done.load(std::memory_order_acquire) || scope->failed)
            throw std::runtime_error("geometry upload error scope failed or timed out");
    }
    if(!revision->vertices || !revision->indices)throw std::runtime_error("geometry GPU allocation failed");
    return revision;
}
HardwareGeometry::~HardwareGeometry() {
    // All owners, including completed submissions, retire on the graphics owner.
    if(std::this_thread::get_id()!=owner) std::terminate();
    if(vertices) wgpuBufferRelease(vertices);
    if(indices) wgpuBufferRelease(indices);
}
}
