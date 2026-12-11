#include "nanite_webgpu/HybridVisibility.h"
#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuHybrid.h"
#ifdef NANITE_WEBGPU_WGPU
#include <webgpu/wgpu.h>
#endif
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace nanite_webgpu {
namespace {
void replace(std::string& s,std::string_view before,std::string_view after) {
 auto at=s.find(before);if(at==s.npos)throw std::runtime_error("internal geometry shader contract changed");s.replace(at,before.size(),after);
}
using ErrorScopes=AllocationScope;
WGPUShaderModule module(WGPUDevice device,const std::string& text) {
    WGPUShaderSourceWGSL code{};code.chain.sType=WGPUSType_ShaderSourceWGSL;code.code={text.data(),text.size()};
    WGPUShaderModuleDescriptor desc{};desc.nextInChain=&code.chain;return wgpuDeviceCreateShaderModule(device,&desc);
}
WGPUBindGroupLayout layout(WGPUDevice device,bool compute,bool compact) {
    std::array<WGPUBindGroupLayoutEntry,8> entries{};
    for(unsigned i=0;i<(compact?8u:7u);i++) {auto& e=entries[i];e.binding=i;
        e.visibility=compute?WGPUShaderStage_Compute:(WGPUShaderStage_Vertex|WGPUShaderStage_Fragment);
        e.buffer.type=i==5?WGPUBufferBindingType_Uniform:((i==3 || i==6 || i==7) && compute?WGPUBufferBindingType_Storage:WGPUBufferBindingType_ReadOnlyStorage);}
    WGPUBindGroupLayoutDescriptor desc{};desc.entryCount=compact?8:7;desc.entries=entries.data();
    return wgpuDeviceCreateBindGroupLayout(device,&desc);
}
}

bool GpuHybrid::Ready()const{return state->completed.load(std::memory_order_acquire)==ErrorScopeCount && !state->failed.load();}
bool GpuHybrid::Failed()const{return state->failed.load();}
std::shared_ptr<GpuHybrid> GpuHybrid::Create(WGPUDevice device,WGPUBindGroupLayout material,WGPUBindGroupLayout shadow,
    WGPUTextureFormat color,WGPUTextureFormat depth,std::string_view pbr) {
#if !defined(NANITE_WEBGPU_WGPU)
    if(!wgpuDeviceHasFeature(device,WGPUFeatureName_AtomicVec2uMinMax))throw std::runtime_error("Hybrid atomic feature not enabled");
#else
    if(!wgpuDeviceHasFeature(device,static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64)) ||
       !wgpuDeviceHasFeature(device,static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64AtomicMinMax)))throw std::runtime_error("Hybrid native u64 features not enabled");
#endif
#ifdef NANITE_WEBGPU_WGPU
    // Exact one-ULP ordering failed on the pinned Vulkan Depth24Plus profile.
    // Require standardized binary32 attachment depth; hardware fallback remains caller policy.
    if(depth!=WGPUTextureFormat_Depth32Float)throw std::runtime_error("Hybrid wgpu-native requires the qualified Depth32Float profile; use hardware rendering otherwise");
#endif
    const bool compact=std::getenv("NANITE_WEBGPU_HYBRID_COMPACT") && std::string_view(std::getenv("NANITE_WEBGPU_HYBRID_COMPACT"))=="1";
    WGPULimits limits{};
    if(wgpuDeviceGetLimits(device,&limits)!=WGPUStatus_Success || limits.maxBindGroups<4 || limits.maxStorageBuffersPerShaderStage<(compact?7u:6u))
        throw std::runtime_error("Hybrid storage/layout limits unavailable; hardware fallback");
    auto result=std::make_shared<GpuHybrid>();auto shaders=BuildHybridShaders(pbr,
#ifdef NANITE_WEBGPU_WGPU
 VisibilityAtomic::NativeU64
#else
 VisibilityAtomic::DawnVec2
#endif
 );
    result->compactEnabled=compact;
    if(compact) {
        replace(shaders.render,R"(@vertex fn hybrid_hardware(@builtin(vertex_index) id:u32)->VertexOut {
 var v=hybrid_vertex_data(id);
 let owner=triangleRecords[id/3u].header;
 if(owner.x==1u && owner.y>=3u && owner.y<=10u && owner.w==1u){v.clipPos=vec4f(2,2,2,1);}
 return v;
})",R"(@group(3) @binding(7) var<storage,read> hardwareWork:array<u32>;
@vertex fn hybrid_hardware(@builtin(vertex_index) id:u32)->VertexOut {
 return hybrid_vertex_data(hardwareWork[arrayLength(&hybridArguments)*4u+id]);
})");
    }
    ErrorScopes errors(device,result->state);result->computeLayout=layout(device,true,compact);result->renderLayout=layout(device,false,compact);
    WGPUPipelineLayoutDescriptor pl{};pl.bindGroupLayoutCount=1;pl.bindGroupLayouts=&result->computeLayout;
    auto computeLayout=wgpuDeviceCreatePipelineLayout(device,&pl);
    auto cs=module(device,shaders.clear);auto rs=module(device,shaders.raster);auto vs=module(device,shaders.render);
    WGPUComputePipelineDescriptor cp{};cp.layout=computeLayout;cp.compute.module=cs;cp.compute.entryPoint={"hybrid_clear",12};
    result->clear=wgpuDeviceCreateComputePipeline(device,&cp);
    cp.compute.module=rs;cp.compute.entryPoint={"hybrid_raster",13};result->raster=wgpuDeviceCreateComputePipeline(device,&cp);
    if(compact){auto cs=module(device,BuildHybridCompactionShader());cp.compute.module=cs;cp.compute.entryPoint={"hybrid_compact_prefix",21};
        result->compact=wgpuDeviceCreateComputePipeline(device,&cp);
        cp.compute.entryPoint={"hybrid_compact_blocks",21};result->compactBlocks=wgpuDeviceCreateComputePipeline(device,&cp);
        cp.compute.entryPoint={"hybrid_compact_emit",19};result->compactEmit=wgpuDeviceCreateComputePipeline(device,&cp);
        wgpuShaderModuleRelease(cs);}
    WGPUBindGroupLayoutDescriptor emptyDesc{};auto empty=wgpuDeviceCreateBindGroupLayout(device,&emptyDesc);
    const WGPUBindGroupLayout groups[]={material,shadow,empty,result->renderLayout};pl.bindGroupLayoutCount=4;pl.bindGroupLayouts=groups;
    auto renderLayout=wgpuDeviceCreatePipelineLayout(device,&pl);
    WGPUColorTargetState target{};target.format=color;target.writeMask=WGPUColorWriteMask_All;
    WGPUFragmentState fragment{};fragment.module=vs;fragment.entryPoint={"fragment_shader_main",20};fragment.targetCount=1;fragment.targets=&target;
    WGPUDepthStencilState ds{};ds.format=depth;ds.depthWriteEnabled=WGPUOptionalBool_True;ds.depthCompare=WGPUCompareFunction_Less;
    WGPURenderPipelineDescriptor rp{};rp.layout=renderLayout;rp.vertex.module=vs;rp.vertex.entryPoint={"hybrid_hardware",15};rp.fragment=&fragment;
    rp.depthStencil=&ds;rp.primitive.topology=WGPUPrimitiveTopology_TriangleList;rp.multisample.count=1;rp.multisample.mask=~0u;
    for(unsigned sided=0;sided<2;sided++)for(unsigned mirror=0;mirror<2;mirror++) {
        rp.primitive.cullMode=sided?WGPUCullMode_None:WGPUCullMode_Back;rp.primitive.frontFace=mirror?WGPUFrontFace_CW:WGPUFrontFace_CCW;
        result->hardware[sided*2+mirror]=wgpuDeviceCreateRenderPipeline(device,&rp);
    }
    rp.vertex.entryPoint={"hybrid_fullscreen",17};fragment.entryPoint={"hybrid_resolve",14};rp.primitive.cullMode=WGPUCullMode_None;
    result->resolve=wgpuDeviceCreateRenderPipeline(device,&rp);
    rp.vertex.entryPoint={"hybrid_native_vertex",20};fragment.entryPoint={"hybrid_native_resolve",21};
    result->nativeResolve=wgpuDeviceCreateRenderPipeline(device,&rp);
    for(auto s:{cs,rs,vs})if(s)wgpuShaderModuleRelease(s);
    if(computeLayout)wgpuPipelineLayoutRelease(computeLayout);if(renderLayout)wgpuPipelineLayoutRelease(renderLayout);if(empty)wgpuBindGroupLayoutRelease(empty);
    return result;
}
GpuHybrid::~GpuHybrid() {
    if(std::this_thread::get_id()!=owner)std::terminate();
    for(auto p:hardware)if(p)wgpuRenderPipelineRelease(p);if(resolve)wgpuRenderPipelineRelease(resolve);
    if(nativeResolve)wgpuRenderPipelineRelease(nativeResolve);
    if(clear)wgpuComputePipelineRelease(clear);if(raster)wgpuComputePipelineRelease(raster);
    if(compact)wgpuComputePipelineRelease(compact);
    if(compactBlocks)wgpuComputePipelineRelease(compactBlocks);if(compactEmit)wgpuComputePipelineRelease(compactEmit);
    if(computeLayout)wgpuBindGroupLayoutRelease(computeLayout);if(renderLayout)wgpuBindGroupLayoutRelease(renderLayout);
}

std::uint64_t HybridFrame::RequiredBytes(const GpuFramePlan& plan,std::uint32_t width,std::uint32_t height,bool compact) {
    if(!width||!height||width>16384||height>16384||!plan.batches||plan.batches>1024||plan.referenceBytes>(64ull<<20)||plan.referenceBytes%16||plan.indirectBytes!=plan.batches*16ull)throw std::invalid_argument("hybrid resource plan");
    const auto pixels=std::uint64_t(width)*height;
    const auto records=(plan.referenceBytes/16/3)*sizeof(HybridTriangleRecord);
    const auto hardware=compact?plan.indirectBytes+plan.referenceBytes/4+(plan.referenceBytes/16/3)*8:0;
    const auto bytes=pixels*8+plan.batches*256ull+records+hardware;
    if(bytes>(64ull<<20))throw std::runtime_error("hybrid aggregate resource budget");return bytes;
}
std::shared_ptr<HybridFrame> HybridFrame::Create(WGPUDevice device,std::shared_ptr<GpuHybrid> program,
    const std::shared_ptr<GpuDrivenFrame>& frameOwner,std::uint32_t width,std::uint32_t height,std::shared_ptr<const void> budget) {
    const auto& frame=*frameOwner;
    WGPULimits limits{};if(wgpuDeviceGetLimits(device,&limits)!=WGPUStatus_Success)
        throw std::runtime_error("Hybrid device limits unavailable; hardware fallback");
    const auto pixels=std::uint64_t(width)*height;
    const auto recordBytes=(frame.plan.referenceBytes/16/3)*336ull;
    const auto hardwareBytes=program && program->compactEnabled?frame.plan.indirectBytes+frame.plan.referenceBytes/4+(frame.plan.referenceBytes/16/3)*8:0;
    const auto bytes=RequiredBytes(frame.plan,width,height,program&&program->compactEnabled);
    if(!program || !program->Ready() || !budget || !recordBytes || !width || !height || width>16384 || height>16384 ||
       pixels*8>limits.maxStorageBufferBindingSize || pixels*8>limits.maxBufferSize || recordBytes>limits.maxStorageBufferBindingSize || recordBytes>limits.maxBufferSize || (pixels+63)/64>limits.maxComputeWorkgroupsPerDimension ||
       frame.plan.referenceBytes/16/3>=UINT32_MAX-1 || !frame.plan.batches || frame.plan.batches>1024 ||
       !limits.minUniformBufferOffsetAlignment || 256%limits.minUniformBufferOffsetAlignment)
        throw std::runtime_error("Hybrid frame capacity rejected; hardware fallback");
    if(hardwareBytes>limits.maxStorageBufferBindingSize || hardwareBytes>limits.maxBufferSize || frame.plan.indirectBytes!=frame.plan.batches*16ull)
        throw std::runtime_error("Hybrid hardware compaction capacity rejected; hardware fallback");
    for(const auto& reservation:frame.plan.reservations)
        if((std::uint64_t(reservation.capacity)/3+63)/64>limits.maxComputeWorkgroupsPerDimension)
            throw std::runtime_error("Hybrid triangle dispatch capacity rejected; hardware fallback");
        else if(hardwareBytes && (reservation.capacity%3 || reservation.capacity/3>65536))
            throw std::runtime_error("Hybrid stable compaction work bound rejected; hardware fallback");
    auto result=std::shared_ptr<HybridFrame>(new HybridFrame(bytes));
    result->frameIdentity=frameOwner;result->program=std::move(program);result->geometry=frame.geometry;result->plan=frame.plan;result->width=width;result->height=height;result->budget=std::move(budget);
    result->computeGroups.reserve(frame.plan.batches);result->renderGroups.reserve(frame.plan.batches);
    ErrorScopes errors(device,result->state);WGPUBufferDescriptor bd{};bd.size=pixels*8;bd.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc;
    result->visibility=wgpuDeviceCreateBuffer(device,&bd);bd.size=frame.plan.batches*256ull;bd.usage=WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc;
    result->parameters=wgpuDeviceCreateBuffer(device,&bd);
    bd.size=recordBytes;bd.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc;result->records=wgpuDeviceCreateBuffer(device,&bd);
    if(hardwareBytes){bd.size=hardwareBytes;bd.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_Indirect|WGPUBufferUsage_CopySrc;
        result->hardwareWork=wgpuDeviceCreateBuffer(device,&bd);}
    for(unsigned batch=0;batch<frame.plan.batches;batch++)for(unsigned compute=0;compute<2;compute++) {
        const WGPUBuffer buffers[]={frame.geometry->source->vertices,frame.references,frame.instances,result->visibility,frame.arguments,result->parameters,result->records,result->hardwareWork};
        const std::uint64_t sizes[]={WGPU_WHOLE_SIZE,frame.plan.referenceBytes,frame.plan.instanceBytes,pixels*8,frame.plan.indirectBytes,96,recordBytes,hardwareBytes};
        std::array<WGPUBindGroupEntry,8> entries{};const unsigned count=hardwareBytes?8:7;
        for(unsigned i=0;i<count;i++){entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=sizes[i];entries[i].offset=i==5?batch*256ull:0;}
        WGPUBindGroupDescriptor bg{};bg.layout=compute?result->program->computeLayout:result->program->renderLayout;bg.entryCount=count;bg.entries=entries.data();
        auto group=wgpuDeviceCreateBindGroup(device,&bg);(compute?result->computeGroups:result->renderGroups).push_back(group);
    }
    return result;
}
bool HybridFrame::Ready()const{return state->completed.load(std::memory_order_acquire)==ErrorScopeCount && !state->failed.load();}
bool HybridFrame::Failed()const{return state->failed.load();}
bool HybridFrame::Matches(const GpuDrivenFrame& frame,std::uint32_t w,std::uint32_t h)const {
    return frameIdentity.lock().get()==&frame && geometry==frame.geometry && width==w && height==h;
}
void HybridFrame::Encode(WGPUQueue queue,WGPUCommandEncoder encoder,const math::Mat4& vp,std::span<const HybridBatch> batches,const std::function<void(unsigned)>& marker) {
    if(std::this_thread::get_id()!=owner || !Ready() || batches.size()!=plan.batches)throw std::runtime_error("Hybrid frame not ready");
    struct alignas(16) Parameters {float vp[16];std::uint32_t dims[4],bounds[4];};static_assert(sizeof(Parameters)==96);
    std::vector<std::byte> upload(plan.batches*256ull);
    for(unsigned b=0;b<plan.batches;b++) {
        Parameters p{};std::memcpy(p.vp,vp.m,sizeof(p.vp));p.dims[0]=width;p.dims[1]=height;p.dims[2]=batches[b].mirrored;p.dims[3]=batches[b].doubleSided;
        p.bounds[0]=b;p.bounds[1]=plan.referenceBytes/16;
        // The actual physical storage capacity, including padded page slots.
        p.bounds[2]=static_cast<std::uint32_t>(wgpuBufferGetSize(geometry->source->vertices)/56);
        p.bounds[3]=plan.instances;std::memcpy(upload.data()+b*256,&p,sizeof(p));
    }
    wgpuQueueWriteBuffer(queue,parameters,0,upload.data(),upload.size());
    if(marker)marker(0);
    auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,program->clear);
    wgpuComputePassEncoderSetBindGroup(pass,0,computeGroups[0],0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(pass,(std::uint64_t(width)*height+63)/64,1,1);
    wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);
    if(marker)marker(1);
    pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,program->raster);
    for(unsigned b=0;b<plan.batches;b++) {
        wgpuComputePassEncoderSetBindGroup(pass,0,computeGroups[b],0,nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass,(plan.reservations[b].capacity/3+63)/64,1,1);
    }
    wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);
    if(marker)marker(2);
    if(program->compactEnabled) {
        for(auto pipeline:{program->compactBlocks,program->compact,program->compactEmit}) {
            pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,pipeline);
            for(unsigned b=0;b<plan.batches;b++) {
                wgpuComputePassEncoderSetBindGroup(pass,0,computeGroups[b],0,nullptr);
                wgpuComputePassEncoderDispatchWorkgroups(pass,pipeline==program->compact?1:(plan.reservations[b].capacity/3+63)/64,1,1);
            }
            wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);
        }
    }
    if(marker)marker(3);
}
void HybridFrame::Draw(WGPURenderPassEncoder pass,std::uint32_t batch,bool sided,bool mirrored) {
    if(std::this_thread::get_id()!=owner || !Ready() || batch>=plan.batches)throw std::runtime_error("Invalid hybrid draw");
    wgpuRenderPassEncoderSetBindGroup(pass,3,renderGroups[batch],0,nullptr);
    const auto frame=frameIdentity.lock();if(!frame)throw std::runtime_error("Expired hybrid frame draw");
    wgpuRenderPassEncoderSetPipeline(pass,program->nativeResolve);
    wgpuRenderPassEncoderDrawIndirect(pass,frame->arguments,batch*16ull);
    wgpuRenderPassEncoderSetPipeline(pass,program->hardware[unsigned(sided)*2+unsigned(mirrored)]);
    wgpuRenderPassEncoderDrawIndirect(pass,hardwareWork?hardwareWork:frame->arguments,batch*16ull);
}
HybridFrame::~HybridFrame() {
    if(std::this_thread::get_id()!=owner)std::terminate();
    for(auto& groups:{&computeGroups,&renderGroups})for(auto g:*groups)if(g)wgpuBindGroupRelease(g);
    if(visibility)wgpuBufferRelease(visibility);if(parameters)wgpuBufferRelease(parameters);if(records)wgpuBufferRelease(records);
    if(hardwareWork)wgpuBufferRelease(hardwareWork);
}
}
