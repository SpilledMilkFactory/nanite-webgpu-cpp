#include "nanite_webgpu/GpuMetadata.h"
#include "nanite_webgpu/webgpu/Limits.h"
#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuDrivenGeometry.h"
#include "nanite_webgpu/GpuDrivenShaders.h"
#include "nanite_webgpu/GraphicsOperations.h"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
void require(bool value,const char* why){if(!value)throw std::runtime_error(why);}
using ScopeGuard=AllocationScope;
WGPUBuffer buffer(WGPUDevice d,std::uint64_t size,WGPUBufferUsage usage) {
    WGPUBufferDescriptor desc{};desc.size=size;desc.usage=usage;
    auto b=wgpuDeviceCreateBuffer(d,&desc);require(b,"GPU-driven buffer creation failed");return b;
}
WGPUBindGroup bind(WGPUDevice d,WGPUBindGroupLayout layout,std::span<const WGPUBuffer> buffers) {
    std::vector<WGPUBindGroupEntry> entries(buffers.size());
    for(unsigned i=0;i<entries.size();++i){entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=wgpuBufferGetSize(buffers[i]);}
    WGPUBindGroupDescriptor desc{};desc.layout=layout;desc.entryCount=entries.size();desc.entries=entries.data();
    auto result=wgpuDeviceCreateBindGroup(d,&desc);require(result,"GPU-driven binding creation failed");return result;
}
WGPUBindGroupLayout layout(WGPUDevice d,bool pulling) {
    std::vector<WGPUBindGroupLayoutEntry> entries(pulling?3:8);
    for(unsigned i=0;i<entries.size();++i){auto& e=entries[i];e.binding=i;e.visibility=pulling?WGPUShaderStage_Vertex:WGPUShaderStage_Compute;
        e.buffer.type=pulling || i<3?WGPUBufferBindingType_ReadOnlyStorage:WGPUBufferBindingType_Storage;
        if(!pulling && i==7)e.buffer.type=WGPUBufferBindingType_Uniform;
    }
    WGPUBindGroupLayoutDescriptor desc{};desc.entryCount=entries.size();desc.entries=entries.data();
    auto result=wgpuDeviceCreateBindGroupLayout(d,&desc);require(result,"GPU-driven layout creation failed");return result;
}
}
WGPUBindGroupLayout CreateGpuPullingLayout(WGPUDevice d){return layout(d,true);}
std::shared_ptr<GpuDrivenGeometry> GpuDrivenGeometry::Create(WGPUDevice d,WGPUQueue q,std::shared_ptr<const HardwareGeometry> src) {
    require(d && q && src && src->hierarchy,"GPU-driven source unavailable");
    require((wgpuBufferGetUsage(src->vertices)&WGPUBufferUsage_Storage) &&
        (wgpuBufferGetUsage(src->indices)&WGPUBufferUsage_Storage),"GPU geometry is not storage-readable");
    WGPULimits limits{};require(wgpuDeviceGetLimits(d,&limits)==WGPUStatus_Success,"GPU limits unavailable");
    auto out=std::shared_ptr<GpuDrivenGeometry>(new GpuDrivenGeometry);out->source=std::move(src);
    out->allocation=std::make_shared<GpuAllocationStatus>();ScopeGuard scopes(d,out->allocation);
    out->packing=PackGpuHierarchy(*out->source->hierarchy);
    auto& p=out->packing;
    auto words=PackGpuMetadata(p,out->source->ranges,out->source->pageMappings,out->source->residencyGeneration,
        wgpuBufferGetSize(out->source->vertices)/sizeof(HardwareVertex),wgpuBufferGetSize(out->source->indices)/4,CaptureGraphicsLimits(limits));
    out->bytes=words.size()*4ull;
    for(auto n:{out->bytes,wgpuBufferGetSize(out->source->vertices),wgpuBufferGetSize(out->source->indices)})
        require(n<=limits.maxStorageBufferBindingSize && n<=limits.maxBufferSize,"GPU immutable binding limit");
    out->metadata=buffer(d,out->bytes,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(q,out->metadata,0,words.data(),out->bytes);
    out->computeLayout=layout(d,false);out->pullingLayout=layout(d,true);
    WGPUShaderSourceWGSL source{};source.chain.sType=WGPUSType_ShaderSourceWGSL;source.code={GpuSelectionShader.data(),GpuSelectionShader.size()};
    WGPUShaderModuleDescriptor sd{};sd.nextInChain=&source.chain;auto shader=wgpuDeviceCreateShaderModule(d,&sd);
    WGPUPipelineLayoutDescriptor ld{};ld.bindGroupLayoutCount=1;ld.bindGroupLayouts=&out->computeLayout;
    auto pipelineLayout=wgpuDeviceCreatePipelineLayout(d,&ld);
    auto pipeline=[&](const char* entry){WGPUComputePipelineDescriptor desc{};desc.layout=pipelineLayout;
        desc.compute.module=shader;desc.compute.entryPoint={entry,std::strlen(entry)};return wgpuDeviceCreateComputePipeline(d,&desc);};
    const char* parallel=std::getenv("NANITE_WEBGPU_PARALLEL_EMIT");
    out->parallelEmission=!parallel || std::string_view(parallel)!="0";
    out->selectPipeline=pipeline("select_cut");out->prefixPipeline=pipeline("prefix_batches");
    out->emitPipeline=pipeline("emit_references");
    if(out->parallelEmission)out->parallelEmitPipeline=pipeline("emit_references_parallel");
    wgpuPipelineLayoutRelease(pipelineLayout);wgpuShaderModuleRelease(shader);
    require(out->selectPipeline && out->prefixPipeline && out->emitPipeline &&
        (!out->parallelEmission || out->parallelEmitPipeline),"GPU compute pipelines failed");return out;
}
GpuDrivenGeometry::~GpuDrivenGeometry() {
    if(std::this_thread::get_id()!=owner)std::terminate();
    for(auto p:{selectPipeline,prefixPipeline,emitPipeline,parallelEmitPipeline})if(p)wgpuComputePipelineRelease(p);
    for(auto l:{computeLayout,pullingLayout})if(l)wgpuBindGroupLayoutRelease(l);
    if(metadata)wgpuBufferRelease(metadata);
}
std::shared_ptr<GpuDrivenFrame> GpuDrivenFrame::Create(WGPUDevice d,const GpuFramePlan& plan,
    std::shared_ptr<const GpuDrivenGeometry> g) {
    require(d && g && g->AllocationReady(),"GPU frame missing/unvalidated geometry");
    WGPULimits limits{};require(wgpuDeviceGetLimits(d,&limits)==WGPUStatus_Success,"GPU frame limits unavailable");
    require(plan.instances && plan.instances<=4096 && plan.primitives==g->packing.capacity.primitiveIndices.size() &&
        plan.batches && plan.batches<=1024 && plan.reservations.size()==plan.batches &&
        plan.requestCapacity<=64 && plan.selectionStride==4+2*g->packing.capacity.bundles+(plan.requestCapacity?4+plan.requestCapacity:0) &&
        (g->source->pageMappings.empty() || plan.requestCapacity),"GPU frame plan shape");
    require(std::uint64_t(plan.instances)*plan.primitives<=8000000ull/plan.batches &&
        g->packing.bundles.size()<=4000000ull/plan.instances,"GPU frame plan work limit");
    std::uint64_t references=0;for(const auto& r:plan.reservations){require(r.firstVertex==references && r.capacity<=UINT32_MAX-references,"GPU frame plan reservation");references+=r.capacity;}
    require(plan.instanceBytes==std::uint64_t(plan.instances)*sizeof(GpuSelectionInstance) &&
        plan.mappingBytes==(std::uint64_t(plan.instances)*plan.primitives+plan.batches)*16 &&
        plan.selectionBytes==std::uint64_t(plan.instances)*plan.selectionStride*4 &&
        plan.referenceBytes==std::max(std::uint64_t(16),references*16) && plan.indirectBytes==plan.batches*16ull,"GPU frame plan sizes");
    std::uint64_t aggregate=16;for(auto bytes:{plan.instanceBytes,plan.mappingBytes,plan.selectionBytes,plan.referenceBytes,plan.indirectBytes}){
        require(bytes<=limits.maxStorageBufferBindingSize && bytes<=limits.maxBufferSize && bytes<=(64ull<<20)-aggregate,"GPU frame plan resource limit");aggregate+=bytes;}
    require(aggregate==plan.totalBytes,"GPU frame plan total");
    // Recompute from capacities at the calling admission boundary. This function is
    // deliberately not a public untrusted-layout reader.
    auto out=std::shared_ptr<GpuDrivenFrame>(new GpuDrivenFrame);out->plan=plan;out->geometry=std::move(g);
    // Bound repeated selected-cut examination across primitive groups. Sources
    // exceeding the shared work/dispatch envelope retain the original emitter,
    // not partial geometry or a new per-frame CPU selection path.
    out->parallelEmission=out->geometry->parallelEmission &&
        plan.instances<=limits.maxComputeWorkgroupsPerDimension && plan.primitives<=limits.maxComputeWorkgroupsPerDimension &&
        out->geometry->packing.bundles.size()*std::uint64_t(plan.instances)*plan.primitives<=4000000ull;
    out->allocation=std::make_shared<GpuAllocationStatus>();ScopeGuard scopes(d,out->allocation);
    constexpr auto rw=WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc;
    out->instances=buffer(d,plan.instanceBytes,rw);out->mappings=buffer(d,plan.mappingBytes,rw);
    out->selected=buffer(d,plan.selectionBytes,rw);out->references=buffer(d,plan.referenceBytes,rw);
    out->arguments=buffer(d,plan.indirectBytes,rw|WGPUBufferUsage_Indirect);
    out->configuration=buffer(d,16,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst);
    const WGPUBuffer compute[]={out->geometry->metadata,out->instances,out->geometry->source->indices,out->mappings,
        out->selected,out->references,out->arguments,out->configuration};
    out->computeBindings=bind(d,out->geometry->computeLayout,compute);
    const WGPUBuffer pulling[]={out->geometry->source->vertices,out->references,out->instances};
    out->pullingBindings=bind(d,out->geometry->pullingLayout,pulling);
    return out;
}
bool GpuDrivenFrame::AllocationReady() const {return allocation->completed.load(std::memory_order_acquire)==ErrorScopeCount && !allocation->failed.load();}
bool GpuDrivenFrame::AllocationFailed() const {return allocation->failed.load();}
void GpuDrivenFrame::Encode(WGPUQueue queue,WGPUCommandEncoder encoder,std::span<const GpuSelectionInstance> input,
    std::span<const std::uint32_t> mapping,const std::function<void(unsigned)>& diagnosticMarker) {
    require(std::this_thread::get_id()==owner,"GPU frame graphics owner required");
    require(!encoded && AllocationReady() && queue && encoder && input.size()==plan.instances &&
        mapping.size()==std::uint64_t(plan.instances)*plan.primitives,"GPU frame encode inputs/reuse");
    unsigned stage=0;
    GraphicsOperations ops;
    ops.write=[&](SelectionBuffer slot,std::span<const std::byte> bytes){
        const auto buffer=slot==SelectionBuffer::Instances?instances:slot==SelectionBuffer::Mappings?mappings:configuration;
        wgpuQueueWriteBuffer(queue,buffer,0,bytes.data(),bytes.size());
    };
    ops.dispatch=[&](SelectionStage kind,std::uint32_t x,std::uint32_t y){
        const auto pipeline=kind==SelectionStage::Select?geometry->selectPipeline:kind==SelectionStage::Prefix?geometry->prefixPipeline:
            kind==SelectionStage::ParallelEmit?geometry->parallelEmitPipeline:geometry->emitPipeline;
        if(diagnosticMarker)diagnosticMarker(stage++);
        WGPUComputePassDescriptor desc{};auto pass=wgpuCommandEncoderBeginComputePass(encoder,&desc);
        require(pass,"GPU compute pass failed");wgpuComputePassEncoderSetPipeline(pass,pipeline);
        wgpuComputePassEncoderSetBindGroup(pass,0,computeBindings,0,nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass,x,y,1);
        wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);
        if(diagnosticMarker)diagnosticMarker(stage++);
    };
    EncodeSelection(plan,geometry->packing.capacity,input,mapping,parallelEmission,ops);
    encoded=true;
}
GpuDrivenFrame::~GpuDrivenFrame() {
    if(std::this_thread::get_id()!=owner)std::terminate();
    for(auto b:{computeBindings,pullingBindings})if(b)wgpuBindGroupRelease(b);
    for(auto b:{instances,mappings,selected,references,arguments,configuration})if(b)wgpuBufferRelease(b);
}
}
