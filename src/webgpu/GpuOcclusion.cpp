#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuOcclusion.h"
#include "nanite_webgpu/GpuDrivenShaders.h"
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
using Scopes=AllocationScope;
bool ready(const std::shared_ptr<GpuAllocationStatus>& s){return s->completed.load(std::memory_order_acquire)==ErrorScopeCount && !s->failed.load();}
WGPUBindGroupLayout layout(WGPUDevice d,std::span<const WGPUBindGroupLayoutEntry> entries){
    WGPUBindGroupLayoutDescriptor desc{};desc.entryCount=entries.size();desc.entries=entries.data();
    auto result=wgpuDeviceCreateBindGroupLayout(d,&desc);require(result,"Occlusion bind layout failed");return result;}
WGPUBindGroup binding(WGPUDevice d,WGPUBindGroupLayout l,std::span<const WGPUBindGroupEntry> entries){
    WGPUBindGroupDescriptor desc{};desc.layout=l;desc.entryCount=entries.size();desc.entries=entries.data();
    auto result=wgpuDeviceCreateBindGroup(d,&desc);require(result,"Occlusion bindings failed");return result;}
WGPUShaderModule shader(WGPUDevice d,std::string_view code){WGPUShaderSourceWGSL source{};
    source.chain.sType=WGPUSType_ShaderSourceWGSL;source.code={code.data(),code.size()};
    WGPUShaderModuleDescriptor desc{};desc.nextInChain=&source.chain;return wgpuDeviceCreateShaderModule(d,&desc);}
WGPUPipelineLayout pipelineLayout(WGPUDevice d,std::span<const WGPUBindGroupLayout> groups){
    WGPUPipelineLayoutDescriptor desc{};desc.bindGroupLayoutCount=groups.size();desc.bindGroupLayouts=groups.data();
    return wgpuDeviceCreatePipelineLayout(d,&desc);}
WGPUComputePipeline compute(WGPUDevice d,WGPUPipelineLayout l,WGPUShaderModule s,const char* name){
    WGPUComputePipelineDescriptor desc{};desc.layout=l;desc.compute.module=s;desc.compute.entryPoint={name,std::strlen(name)};
    return wgpuDeviceCreateComputePipeline(d,&desc);}
constexpr std::string_view reductionShader=R"WGSL(
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var destination:texture_storage_2d<r32float,write>;
@compute @workgroup_size(8,8)
fn reduce(@builtin(global_invocation_id) id:vec3u) {
 let size=textureDimensions(destination);if(any(id.xy>=size)){return;}
 let sourceSize=textureDimensions(source);var far=0.0f;
 for(var y=0u;y<min(2u,sourceSize.y);y++){for(var x=0u;x<min(2u,sourceSize.x);x++){
  let p=min(id.xy*2u+vec2u(x,y),sourceSize-vec2u(1));let d=textureLoad(source,vec2i(p),0).x;
  if(!(d>=0 && d<=1)){far=1;}else{far=max(far,d);}
 }}textureStore(destination,vec2i(id.xy),vec4f(far));
}
)WGSL";
constexpr std::string_view depthHeader=R"WGSL(
struct Input {model:mat4x4f,lower:array<vec4f,5>,upper:array<vec4f,5>,factors:vec4f,policy:vec4f,config:vec4u,}
@group(0) @binding(0) var<storage,read> vertices:array<f32>;
@group(0) @binding(1) var<storage,read> refs:array<vec4u>;
@group(0) @binding(2) var<storage,read> inputs:array<Input>;
@group(0) @binding(3) var<storage,read> geometry:array<u32>;
@group(1) @binding(0) var<uniform> camera:mat4x4f;
)WGSL";
constexpr std::string_view depthBody=R"WGSL(
struct Out {@invariant @builtin(position) position:vec4f,@location(0) @interpolate(flat) far:f32,}
@vertex fn vertex(@builtin(vertex_index) id:u32)->Out {
 let reference=refs[id];let at=reference.x*14u;
 let position=vec3f(vertices[at],vertices[at+1u],vertices[at+2u]);
 let model=inputs[reference.y].model;let world=model*vec4f(position,1);
 var out:Out;out.position=camera*world;out.far=1;
 // Store a certified far bound for the entire selected representation, not a
 // rounded fragment-depth estimate. Depth24Plus only chooses which actual
 // surface supplies that bound; it is not sampled or copied.
 out.far=bitcast<f32>(reference.w);
 return out;
}
@fragment fn fragment(in:Out)->@location(0) f32 {return in.far;}
)WGSL";
}
std::shared_ptr<GpuOcclusion> GpuOcclusion::Create(WGPUDevice d,WGPUBindGroupLayout selection) {
    WGPULimits limits{};require(wgpuDeviceGetLimits(d,&limits)==WGPUStatus_Success &&
        limits.maxStorageBuffersPerShaderStage>=8 && limits.maxComputeInvocationsPerWorkgroup>=64,"Occlusion device limits");
    auto out=std::make_shared<GpuOcclusion>();Scopes scope(d,out->state);
    std::array<WGPUBindGroupLayoutEntry,4> pull{};
    for(unsigned n=0;n<4;++n){pull[n].binding=n;pull[n].visibility=WGPUShaderStage_Vertex;pull[n].buffer.type=WGPUBufferBindingType_ReadOnlyStorage;}
    out->pulling=layout(d,pull);
    WGPUBindGroupLayoutEntry view{};view.visibility=WGPUShaderStage_Vertex;view.buffer.type=WGPUBufferBindingType_Uniform;
    out->view=layout(d,std::span(&view,1));
    std::array<WGPUBindGroupLayoutEntry,2> reduce{};reduce[0].visibility=WGPUShaderStage_Compute;
    reduce[0].texture.sampleType=WGPUTextureSampleType_UnfilterableFloat;reduce[0].texture.viewDimension=WGPUTextureViewDimension_2D;
    reduce[1].binding=1;reduce[1].visibility=WGPUShaderStage_Compute;reduce[1].storageTexture.access=WGPUStorageTextureAccess_WriteOnly;
    reduce[1].storageTexture.format=WGPUTextureFormat_R32Float;reduce[1].storageTexture.viewDimension=WGPUTextureViewDimension_2D;
    out->reduction=layout(d,reduce);
    std::array<WGPUBindGroupLayoutEntry,2> classify{};classify[0].visibility=WGPUShaderStage_Compute;classify[0].buffer.type=WGPUBufferBindingType_Storage;
    classify[1].binding=1;classify[1].visibility=WGPUShaderStage_Compute;classify[1].texture.sampleType=WGPUTextureSampleType_UnfilterableFloat;
    classify[1].texture.viewDimension=WGPUTextureViewDimension_2D;out->classification=layout(d,classify);
    auto reductionModule=shader(d,reductionShader);auto reductionLayout=pipelineLayout(d,std::span(&out->reduction,1));
    out->reduce=compute(d,reductionLayout,reductionModule,"reduce");wgpuPipelineLayoutRelease(reductionLayout);wgpuShaderModuleRelease(reductionModule);
    const WGPUBindGroupLayout groups[]={selection,out->classification};auto cLayout=pipelineLayout(d,groups);
    auto cModule=shader(d,GpuSelectionShader);out->classify=compute(d,cLayout,cModule,"classify_occlusion");
    out->emit=compute(d,cLayout,cModule,"emit_visible");wgpuPipelineLayoutRelease(cLayout);
    auto prepassLayout=pipelineLayout(d,std::span(&selection,1));
    out->chooseOccluders=compute(d,prepassLayout,cModule,"prepare_occluders");out->emitOccluders=compute(d,prepassLayout,cModule,"emit_occluders");
    wgpuPipelineLayoutRelease(prepassLayout);wgpuShaderModuleRelease(cModule);
    // Certified far bounds were evaluated once per selected bundle by the
    // common M4 interval implementation in emit_occluders, not per vertex here.
    const auto source=std::string(depthHeader)+std::string(depthBody);
    auto depthModule=shader(d,source);const WGPUBindGroupLayout dg[]={out->pulling,out->view};auto dl=pipelineLayout(d,dg);
    WGPUColorTargetState color{};color.format=WGPUTextureFormat_R32Float;color.writeMask=WGPUColorWriteMask_All;
    WGPUFragmentState fragment{};fragment.module=depthModule;fragment.entryPoint={"fragment",8};fragment.targetCount=1;fragment.targets=&color;
    WGPUDepthStencilState ds{};ds.format=WGPUTextureFormat_Depth24Plus;ds.depthWriteEnabled=WGPUOptionalBool_True;ds.depthCompare=WGPUCompareFunction_Less;
    WGPURenderPipelineDescriptor desc{};desc.layout=dl;desc.vertex.module=depthModule;desc.vertex.entryPoint={"vertex",6};desc.fragment=&fragment;
    desc.depthStencil=&ds;desc.primitive.topology=WGPUPrimitiveTopology_TriangleList;desc.multisample.count=1;desc.multisample.mask=~0u;
    for(unsigned s=0;s<2;++s)for(unsigned m=0;m<2;++m){desc.primitive.cullMode=s?WGPUCullMode_None:WGPUCullMode_Back;
        desc.primitive.frontFace=m?WGPUFrontFace_CW:WGPUFrontFace_CCW;out->depth[s*2+m]=wgpuDeviceCreateRenderPipeline(d,&desc);}
    wgpuPipelineLayoutRelease(dl);wgpuShaderModuleRelease(depthModule);
    for(auto pipeline:out->depth)if(!pipeline)out->state->failed.store(true);
    for(auto pipeline:{out->reduce,out->classify,out->emit,out->chooseOccluders,out->emitOccluders})if(!pipeline)out->state->failed.store(true);
    return out;
}
bool GpuOcclusion::Ready()const{return ready(state);}bool GpuOcclusion::Failed()const{return state->failed.load();}
GpuOcclusion::~GpuOcclusion(){if(std::this_thread::get_id()!=owner)std::terminate();
    for(auto p:depth)if(p)wgpuRenderPipelineRelease(p);for(auto p:{reduce,classify,emit,chooseOccluders,emitOccluders})if(p)wgpuComputePipelineRelease(p);
    for(auto l:{pulling,view,reduction,classification})if(l)wgpuBindGroupLayoutRelease(l);}
std::uint64_t OcclusionFrame::EstimateBytes(const OcclusionLayout& p,std::span<const std::shared_ptr<GpuDrivenFrame>> frames) {
    require(frames.size()<=8,"Occlusion source-group limit");
    std::uint64_t total=0;auto charge=[&](std::uint64_t n){require(n<=(64ull<<20)-total,"Occlusion retained-resource budget");total+=n;};
    charge(p.pyramidBytes);charge(p.attachmentBytes);charge(64);
    std::vector<const GpuDrivenGeometry*> sources;
    std::uint64_t queries=0;
    for(const auto& frame:frames){require(frame && frame->geometry && frame->plan.instances,"Occlusion frame identity missing");
        const auto per=frame->geometry->packing.bundles.size()+frame->geometry->packing.capacity.bundles;
        require(per && frame->plan.instances<=(262144ull-queries)/per,"Occlusion query-work admission");queries+=per*frame->plan.instances;
        charge(frame->plan.selectionBytes);charge(frame->plan.totalBytes);
        const auto* source=frame->geometry.get();if(std::find(sources.begin(),sources.end(),source)==sources.end()){
            sources.push_back(source);charge(wgpuBufferGetSize(source->source->vertices));charge(source->bytes);}}
    return total;
}
std::shared_ptr<OcclusionFrame> OcclusionFrame::Create(WGPUDevice d,std::shared_ptr<GpuOcclusion> program,
    std::span<const std::shared_ptr<GpuDrivenFrame>> frames,const OcclusionLayout& requested) {
    require(program && program->Ready(),"Occlusion program pending");WGPULimits limits{};
    require(wgpuDeviceGetLimits(d,&limits)==WGPUStatus_Success,"Occlusion frame limits unavailable");
    auto p=PlanOcclusion(requested.width,requested.height,limits.maxTextureDimension2D,64ull<<20);
    require(limits.maxComputeWorkgroupSizeX>=8 && limits.maxComputeWorkgroupSizeY>=8 &&
        (std::max(1u,p.paddedWidth/2)+7)/8<=limits.maxComputeWorkgroupsPerDimension &&
        (std::max(1u,p.paddedHeight/2)+7)/8<=limits.maxComputeWorkgroupsPerDimension,"Occlusion dispatch limits");
    require(p.paddedWidth==requested.paddedWidth && p.paddedHeight==requested.paddedHeight && p.levels==requested.levels,"Occlusion layout mismatch");
    auto out=std::make_shared<OcclusionFrame>();out->program=std::move(program);out->layout=p;
    out->bytes=EstimateBytes(p,frames);
    for(const auto& frame:frames){require(frame && frame->plan.selectionBytes<=limits.maxStorageBufferBindingSize &&
        frame->plan.selectionBytes<=limits.maxBufferSize,"Occlusion masks admission");}
    // Bind groups can retain a completed source frame's native buffers after
    // the M4 pool drops its C++ record. Charge those references here too, rather
    // than relying on wrapped-release counters or treating them as free memory.
    Scopes scope(d,out->state);
    WGPUTextureDescriptor td{};td.dimension=WGPUTextureDimension_2D;td.size={p.paddedWidth,p.paddedHeight,1};td.mipLevelCount=p.levels;td.sampleCount=1;
    td.format=WGPUTextureFormat_R32Float;td.usage=WGPUTextureUsage_RenderAttachment|WGPUTextureUsage_TextureBinding|WGPUTextureUsage_StorageBinding|WGPUTextureUsage_CopySrc|WGPUTextureUsage_CopyDst;
    out->pyramid=wgpuDeviceCreateTexture(d,&td);require(out->pyramid,"Occlusion pyramid allocation failed");
    td.mipLevelCount=1;td.format=WGPUTextureFormat_Depth24Plus;td.usage=WGPUTextureUsage_RenderAttachment;
    out->depth=wgpuDeviceCreateTexture(d,&td);require(out->depth,"Occlusion depth allocation failed");
    out->depthView=wgpuTextureCreateView(out->depth,nullptr);out->sampled=wgpuTextureCreateView(out->pyramid,nullptr);
    for(unsigned n=0;n<p.levels;++n){WGPUTextureViewDescriptor vd{};vd.format=WGPUTextureFormat_R32Float;vd.dimension=WGPUTextureViewDimension_2D;
        vd.baseMipLevel=n;vd.mipLevelCount=1;vd.arrayLayerCount=1;out->mips.push_back(wgpuTextureCreateView(out->pyramid,&vd));
        if(n){std::array<WGPUBindGroupEntry,2> e{};e[0].textureView=out->mips[n-1];e[1].binding=1;e[1].textureView=out->mips[n];
            out->reduceBindings.push_back(binding(d,out->program->reduction,e));}}
    WGPUBufferDescriptor bd{};bd.size=64;bd.usage=WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst;out->camera=wgpuDeviceCreateBuffer(d,&bd);
    WGPUBindGroupEntry ce{};ce.buffer=out->camera;ce.size=64;out->cameraBinding=binding(d,out->program->view,std::span(&ce,1));
    for(const auto& frame:frames){out->identities.push_back(frame);bd.size=frame->plan.selectionBytes;
        bd.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc;auto mask=wgpuDeviceCreateBuffer(d,&bd);out->masks.push_back(mask);
        std::array<WGPUBindGroupEntry,2> e{};e[0].buffer=mask;e[0].size=bd.size;e[1].binding=1;e[1].textureView=out->sampled;
        out->classifyBindings.push_back(binding(d,out->program->classification,e));
        const WGPUBuffer buffers[]={frame->geometry->source->vertices,frame->references,frame->instances,frame->geometry->metadata};
        std::array<WGPUBindGroupEntry,4> pe{};for(unsigned i=0;i<4;++i){pe[i].binding=i;pe[i].buffer=buffers[i];pe[i].size=wgpuBufferGetSize(buffers[i]);}
        out->pullingBindings.push_back(binding(d,out->program->pulling,pe));}
    return out;
}
bool OcclusionFrame::Ready()const{return ready(state);}bool OcclusionFrame::Failed()const{return state->failed.load();}
bool OcclusionFrame::Matches(std::span<const std::shared_ptr<GpuDrivenFrame>> frames,const OcclusionLayout& p)const {
    if(p.width!=layout.width || p.height!=layout.height || frames.size()!=identities.size())return false;
    for(unsigned n=0;n<frames.size();++n)if(identities[n].lock()!=frames[n])return false;
    return true;
}
WGPUBuffer OcclusionFrame::MaskFor(const GpuDrivenFrame& frame)const {
    for(unsigned n=0;n<identities.size();++n)if(identities[n].lock().get()==&frame)return masks[n];
    return nullptr;
}
void OcclusionFrame::BuildPyramid(WGPUCommandEncoder encoder) {
    require(std::this_thread::get_id()==owner && Ready(),"Occlusion pyramid not owner-ready");
    for(unsigned n=1;n<layout.levels;++n){auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);
        wgpuComputePassEncoderSetPipeline(pass,program->reduce);wgpuComputePassEncoderSetBindGroup(pass,0,reduceBindings[n-1],0,nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass,(std::max(1u,layout.paddedWidth>>n)+7)/8,(std::max(1u,layout.paddedHeight>>n)+7)/8,1);
        wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);}
}
void OcclusionFrame::Encode(WGPUQueue queue,WGPUCommandEncoder encoder,const math::Mat4& vp,std::span<const OcclusionDraw> draws,
    const std::function<void(unsigned)>& marker) {
    require(std::this_thread::get_id()==owner && Ready(),"Occlusion execution not owner-ready");
    // Check every binding before the first command; no partially adopted mask.
    auto find=[&](const auto& frame){return std::find_if(identities.begin(),identities.end(),[&](const auto& p){return p.lock()==frame;});};
    for(const auto& identity:identities)require(!identity.expired(),"Occlusion source frame expired");
    for(const auto& draw:draws)require(draw.frame && draw.batch<draw.frame->plan.batches &&
        find(draw.frame)!=identities.end(),"Occlusion draw identity mismatch");
    depthDrawSlots=static_cast<std::uint32_t>(draws.size());
    if(marker)marker(0);
    for(const auto& weak:identities){const auto frame=weak.lock();
        for(auto [pipeline,groups]:{std::pair{program->chooseOccluders,1u},std::pair{frame->geometry->prefixPipeline,(frame->plan.batches+63)/64},
            std::pair{program->emitOccluders,(frame->plan.instances+63)/64}}){auto cp=wgpuCommandEncoderBeginComputePass(encoder,nullptr);
            wgpuComputePassEncoderSetPipeline(cp,pipeline);wgpuComputePassEncoderSetBindGroup(cp,0,frame->computeBindings,0,nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(cp,groups,1,1);wgpuComputePassEncoderEnd(cp);wgpuComputePassEncoderRelease(cp);}}
    wgpuQueueWriteBuffer(queue,camera,0,vp.m,64);
    WGPURenderPassColorAttachment color{};color.view=mips[0];color.depthSlice=WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp=WGPULoadOp_Clear;color.storeOp=WGPUStoreOp_Store;color.clearValue={1,1,1,1};
    WGPURenderPassDepthStencilAttachment da{};da.view=depthView;da.depthLoadOp=WGPULoadOp_Clear;da.depthStoreOp=WGPUStoreOp_Discard;
    da.depthClearValue=1;da.stencilReadOnly=true;
    WGPURenderPassDescriptor rp{};rp.colorAttachmentCount=1;rp.colorAttachments=&color;rp.depthStencilAttachment=&da;
    auto pass=wgpuCommandEncoderBeginRenderPass(encoder,&rp);
    wgpuRenderPassEncoderSetViewport(pass,0,0,float(layout.width),float(layout.height),0,1);
    for(const auto& draw:draws){const auto at=find(draw.frame)-identities.begin();
        wgpuRenderPassEncoderSetPipeline(pass,program->depth[unsigned(draw.doubleSided)*2+unsigned(draw.mirrored)]);
        wgpuRenderPassEncoderSetBindGroup(pass,0,pullingBindings[at],0,nullptr);wgpuRenderPassEncoderSetBindGroup(pass,1,cameraBinding,0,nullptr);
        wgpuRenderPassEncoderDrawIndirect(pass,draw.frame->arguments,draw.batch*16ull);}
    wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);if(marker)marker(1);
    BuildPyramid(encoder);if(marker)marker(2);
    for(unsigned n=0;n<identities.size();++n){const auto frame=identities[n].lock();
        for(auto [pipeline,count]:{std::pair{program->classify,frame->plan.instances},std::pair{frame->geometry->prefixPipeline,frame->plan.batches},
            std::pair{program->emit,frame->plan.instances}}){auto cp=wgpuCommandEncoderBeginComputePass(encoder,nullptr);
            wgpuComputePassEncoderSetPipeline(cp,pipeline);wgpuComputePassEncoderSetBindGroup(cp,0,frame->computeBindings,0,nullptr);
            if(pipeline!=frame->geometry->prefixPipeline)wgpuComputePassEncoderSetBindGroup(cp,1,classifyBindings[n],0,nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(cp,(count+63)/64,1,1);wgpuComputePassEncoderEnd(cp);wgpuComputePassEncoderRelease(cp);}}
    if(marker)marker(3);
}
OcclusionFrame::~OcclusionFrame(){if(std::this_thread::get_id()!=owner)std::terminate();
    for(const auto& v:{pullingBindings,classifyBindings,reduceBindings})for(auto b:v)if(b)wgpuBindGroupRelease(b);
    if(cameraBinding)wgpuBindGroupRelease(cameraBinding);for(auto b:masks)if(b)wgpuBufferRelease(b);if(camera)wgpuBufferRelease(camera);
    for(auto v:mips)if(v)wgpuTextureViewRelease(v);if(sampled)wgpuTextureViewRelease(sampled);if(depthView)wgpuTextureViewRelease(depthView);
    if(pyramid)wgpuTextureRelease(pyramid);if(depth)wgpuTextureRelease(depth);}
}
