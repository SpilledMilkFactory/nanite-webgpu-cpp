#include "HybridRasterReference.h"
#include "LegacyMaterial.h"
#include "LegacyMaterialAdapter.h"
#include "nanite_webgpu/webgpu/HardwareGeometry.h"
#include <array>
#include <memory>
#include <string>
#include <span>
#include <limits>
#include <stdexcept>
#include <filesystem>
#include <cstdlib>
#include "nanite_webgpu/webgpu/GpuHybrid.h"
#ifdef NANITE_WEBGPU_WGPU
#include <webgpu/wgpu.h>
#endif
#include "nanite_webgpu/HybridVisibility.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

namespace vg=nanite_webgpu;
WGPUTextureFormat TestSceneDepthFormat(){return std::getenv("NANITE_TEST_DEPTH32")?WGPUTextureFormat_Depth32Float:WGPUTextureFormat_Depth24Plus;}
namespace {
struct Unsupported:std::runtime_error {using std::runtime_error::runtime_error;};
void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
struct Device {
    WGPUInstance instance=wgpuCreateInstance(nullptr);WGPUAdapter adapter=nullptr;WGPUDevice device=nullptr;WGPUQueue queue=nullptr;
    std::atomic<unsigned> errors=0;
    template<class F>void wait(F f){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        while(!f() && std::chrono::steady_clock::now()<end){
#ifdef NANITE_WEBGPU_WGPU
 if(device)wgpuDevicePoll(device,false,nullptr);
#endif
 wgpuInstanceProcessEvents(instance);std::this_thread::yield();}check(f(),"GPU callback timed out");}
    explicit Device(bool atomic=true,bool timestamp=false){bool ready=false;
        struct A {WGPUAdapter* a;bool* done;} a{&adapter,&ready};
        WGPURequestAdapterCallbackInfo cb{};cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=&a;
        cb.callback=[](WGPURequestAdapterStatus s,WGPUAdapter v,WGPUStringView,void* p,void*){auto& a=*static_cast<A*>(p);if(s==WGPURequestAdapterStatus_Success)*a.a=v;*a.done=true;};
        wgpuInstanceRequestAdapter(instance,nullptr,cb);wait([&]{return ready;});check(adapter,"adapter missing");
        WGPUDeviceDescriptor desc=WGPU_DEVICE_DESCRIPTOR_INIT;
        std::vector<WGPUFeatureName> features;
#ifdef NANITE_WEBGPU_WGPU
        if(atomic)features={static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64),static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64AtomicMinMax)};
#else
        if(atomic)features={WGPUFeatureName_AtomicVec2uMinMax};
#endif
        if(timestamp)features.push_back(WGPUFeatureName_TimestampQuery);
        for(auto feature:features)check(wgpuAdapterHasFeature(adapter,feature),"required feature unavailable");
        desc.requiredFeatureCount=features.size();desc.requiredFeatures=features.data();
        desc.uncapturedErrorCallbackInfo.userdata1=this;
        desc.uncapturedErrorCallbackInfo.callback=[](WGPUDevice const*,WGPUErrorType,WGPUStringView m,void* p,void*){static_cast<Device*>(p)->errors++;std::cerr<<std::string_view(m.data,m.length)<<'\n';};
        ready=false;struct D {WGPUDevice* d;bool* done;} d{&device,&ready};
        WGPURequestDeviceCallbackInfo dc{};dc.mode=WGPUCallbackMode_AllowProcessEvents;dc.userdata1=&d;
        dc.callback=[](WGPURequestDeviceStatus s,WGPUDevice v,WGPUStringView,void* p,void*){auto& d=*static_cast<D*>(p);if(s==WGPURequestDeviceStatus_Success)*d.d=v;*d.done=true;};
        wgpuAdapterRequestDevice(adapter,&desc,dc);wait([&]{return ready;});check(device,"atomic device creation failed");queue=wgpuDeviceGetQueue(device);

    }
    ~Device(){if(queue)wgpuQueueRelease(queue);if(device){wgpuDeviceDestroy(device);wgpuDeviceRelease(device);}if(instance)wgpuInstanceProcessEvents(instance);
        if(adapter)wgpuAdapterRelease(adapter);if(instance)wgpuInstanceRelease(instance);}
    WGPUBuffer buffer(std::uint64_t size,WGPUBufferUsage flags){WGPUBufferDescriptor d{};d.size=size;d.usage=flags;return wgpuDeviceCreateBuffer(device,&d);}
    WGPUShaderModule shader(const std::string& s){WGPUShaderSourceWGSL w{};w.chain.sType=WGPUSType_ShaderSourceWGSL;w.code={s.data(),s.size()};WGPUShaderModuleDescriptor m{};m.nextInChain=&w.chain;return wgpuDeviceCreateShaderModule(device,&m);}
    void submit(WGPUCommandEncoder e){auto c=wgpuCommandEncoderFinish(e,nullptr);wgpuQueueSubmit(queue,1,&c);wgpuCommandBufferRelease(c);wgpuCommandEncoderRelease(e);}
    std::vector<std::uint32_t> read(WGPUBuffer b) {
        const auto bytes=wgpuBufferGetSize(b);auto staging=buffer(bytes,WGPUBufferUsage_CopyDst|WGPUBufferUsage_MapRead);
        auto encoder=wgpuDeviceCreateCommandEncoder(device,nullptr);wgpuCommandEncoderCopyBufferToBuffer(encoder,b,0,staging,0,bytes);submit(encoder);
        bool ready=false,success=false;struct M {bool* ready;bool* success;} m{&ready,&success};WGPUBufferMapCallbackInfo cb{};
        cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=&m;cb.callback=[](WGPUMapAsyncStatus s,WGPUStringView,void* p,void*){auto& m=*static_cast<M*>(p);*m.success=s==WGPUMapAsyncStatus_Success;*m.ready=true;};
        wgpuBufferMapAsync(staging,WGPUMapMode_Read,0,bytes,cb);wait([&]{return ready;});check(success,"map failed");
        std::vector<std::uint32_t> out(bytes/4);std::memcpy(out.data(),wgpuBufferGetConstMappedRange(staging,0,bytes),bytes);
        wgpuBufferUnmap(staging);wgpuBufferRelease(staging);return out;
    }
};
}
#include "HybridMaterialProfile.h"
#include "HybridClippedMaterialFixture.h"
#include "HybridStageProfile.h"
int main(int argc,char** argv)try {
    const bool disabled=argc==2 && std::string_view(argv[1])=="--feature-disabled";
    const bool perturbedMaterial=argc==2 && std::string_view(argv[1])=="--material-perturbed";
    const bool profileMaterial=argc==2 && std::string_view(argv[1])=="--profile-material";
    const bool clippedMaterial=profileMaterial || perturbedMaterial || (argc==2 && std::string_view(argv[1])=="--material-clipped");
    const bool profile=argc==2 && std::string_view(argv[1])=="--profile-capture";
    Device d(!disabled,profile || profileMaterial);
    if(clippedMaterial) {
        WGPUAdapterInfo info{};wgpuAdapterGetInfo(d.adapter,&info);
        const bool qualified=info.vendorID==0x10de && info.deviceID==0x2206 && info.backendType==WGPUBackendType_Vulkan;wgpuAdapterInfoFreeMembers(info);
        if(!qualified)throw Unsupported("clipped material qualification NOT RUN on unqualified depth profile; ordinary hardware remains available");
        if(const char* output=std::getenv("DWARF_VG_CLIPPED_EVIDENCE")) {
            check(!std::filesystem::exists(output),"clipped material evidence directory already exists");
            std::filesystem::create_directories(output);
        }
    }
    if(disabled){bool rejected=false;try{
            vg::GpuHybrid::Create(d.device,nullptr,nullptr,WGPUTextureFormat_RGBA8Unorm,TestSceneDepthFormat(),ProductionMesh3DShaderSource());
        }catch(const std::runtime_error&){rejected=true;}
        check(rejected && !d.errors,"feature-off hybrid must reject before optional module/pipeline creation");
        std::cout<<"PASS feature-off hybrid rejected before optional shader creation; portable device remains usable\n";return 0;
    }
    const unsigned materialField=clippedMaterial && std::getenv("DWARF_VG_CLIPPED_FIELD")?
        unsigned(std::stoul(std::getenv("DWARF_VG_CLIPPED_FIELD"))):0;
    auto source=nanite_test::BuildTestHybridShaders(nanite_test::BuildHybridDiagnosticShader(ProductionMesh3DShaderSource(),materialField));
    if(materialField) {
        // Only the diagnostic hardware entry still contains derivative builtins;
        // generated resolve already uses its explicit applied gradients.
        for(auto pair:{std::pair{"dpdxFine(","dpdxCoarse("},std::pair{"dpdyFine(","dpdyCoarse("}}) {
            std::size_t at=0;while((at=source.render.find(pair.first,at))!=std::string::npos) {
                source.render.replace(at,std::strlen(pair.first),pair.second);at+=std::strlen(pair.second);
            }
        }
    }
    auto clearShader=d.shader(source.clear),rasterShader=d.shader(source.raster),compactShader=d.shader(vg::BuildHybridCompactionShader());
    // An explicit common layout, not shader-auto layouts whose unused entries differ.
    std::array<WGPUBindGroupLayoutEntry,8> e{};for(unsigned i=0;i<8;i++) {
        e[i].binding=i;e[i].visibility=WGPUShaderStage_Compute;e[i].buffer.type=i==5?WGPUBufferBindingType_Uniform:
            (i==3 || i==6 || i==7)?WGPUBufferBindingType_Storage:WGPUBufferBindingType_ReadOnlyStorage;
    }
    WGPUBindGroupLayoutDescriptor ld{};ld.entryCount=8;ld.entries=e.data();auto layout=wgpuDeviceCreateBindGroupLayout(d.device,&ld);
    WGPUPipelineLayoutDescriptor pl{};pl.bindGroupLayoutCount=1;pl.bindGroupLayouts=&layout;auto pipelineLayout=wgpuDeviceCreatePipelineLayout(d.device,&pl);
    if(profile){hybridStageProfile(d,source,layout,pipelineLayout);
        wgpuPipelineLayoutRelease(pipelineLayout);wgpuBindGroupLayoutRelease(layout);
        wgpuShaderModuleRelease(clearShader);wgpuShaderModuleRelease(rasterShader);wgpuShaderModuleRelease(compactShader);return 0;}
    WGPUComputePipelineDescriptor pd{};pd.layout=pipelineLayout;pd.compute.module=clearShader;pd.compute.entryPoint={"hybrid_clear",12};
    auto clear=wgpuDeviceCreateComputePipeline(d.device,&pd);pd.compute.module=rasterShader;pd.compute.entryPoint={"hybrid_raster",13};auto raster=wgpuDeviceCreateComputePipeline(d.device,&pd);
    pd.compute.module=compactShader;pd.compute.entryPoint={"hybrid_compact_prefix",21};auto compact=wgpuDeviceCreateComputePipeline(d.device,&pd);
    pd.compute.entryPoint={"hybrid_compact_blocks",21};auto compactBlocks=wgpuDeviceCreateComputePipeline(d.device,&pd);
    pd.compute.entryPoint={"hybrid_compact_emit",19};auto compactEmit=wgpuDeviceCreateComputePipeline(d.device,&pd);
    auto hardwareShader=d.shader(R"(
@group(0) @binding(0) var<uniform> projection:mat4x4f;
struct Out {@builtin(position) p:vec4f,@location(0) @interpolate(flat) id:u32,}
@vertex fn vertex(@location(0) p:vec3f,@builtin(vertex_index) id:u32)->Out {
 var o:Out;o.p=projection*vec4f(p,1);o.id=id/3u+1u;return o;
}
@fragment fn fragment(i:Out)->@location(0) vec2u {return vec2u(i.id,bitcast<u32>(i.p.z));}
)");
    WGPUVertexAttribute attr{};attr.format=WGPUVertexFormat_Float32x3;
    WGPUVertexBufferLayout verticesLayout{};verticesLayout.arrayStride=56;verticesLayout.stepMode=WGPUVertexStepMode_Vertex;
    verticesLayout.attributeCount=1;verticesLayout.attributes=&attr;
    WGPUColorTargetState color{};color.format=WGPUTextureFormat_RG32Uint;color.writeMask=WGPUColorWriteMask_All;
    WGPUFragmentState fragment{};fragment.module=hardwareShader;fragment.entryPoint={"fragment",8};fragment.targetCount=1;fragment.targets=&color;
    WGPUDepthStencilState depth{};depth.format=WGPUTextureFormat_Depth32Float;depth.depthCompare=WGPUCompareFunction_Less;depth.depthWriteEnabled=WGPUOptionalBool_True;
    WGPURenderPipelineDescriptor hd{};hd.vertex.module=hardwareShader;hd.vertex.entryPoint={"vertex",6};hd.vertex.bufferCount=1;hd.vertex.buffers=&verticesLayout;
    WGPUBindGroupLayoutEntry he{};he.visibility=WGPUShaderStage_Vertex;he.buffer.type=WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor hld{};hld.entryCount=1;hld.entries=&he;auto commonHardwareLayout=wgpuDeviceCreateBindGroupLayout(d.device,&hld);
    WGPUPipelineLayoutDescriptor hpl{};hpl.bindGroupLayoutCount=1;hpl.bindGroupLayouts=&commonHardwareLayout;
    auto commonHardwarePipelineLayout=wgpuDeviceCreatePipelineLayout(d.device,&hpl);hd.layout=commonHardwarePipelineLayout;
    hd.fragment=&fragment;hd.depthStencil=&depth;hd.primitive.topology=WGPUPrimitiveTopology_TriangleList;hd.primitive.cullMode=WGPUCullMode_None;
    hd.multisample.count=1;hd.multisample.mask=~0u;auto hardware=wgpuDeviceCreateRenderPipeline(d.device,&hd);
    depth.format=TestSceneDepthFormat();auto hardware24=wgpuDeviceCreateRenderPipeline(d.device,&hd);
    auto compositionShader=d.shader(R"(
@group(0) @binding(0) var<storage,read> visibility:array<vec2u>;
@vertex fn vertex(@builtin(vertex_index) id:u32)->@builtin(position) vec4f {
 let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(p[id],0,1);
}
struct Out {@location(0) color:vec2u,@builtin(frag_depth) depth:f32,}
@fragment fn fragment(@builtin(position) p:vec4f)->Out {
 let r=visibility[u32(p.y)*16u+u32(p.x)];if(r.x==0xffffffffu){discard;}
 var out:Out;out.color=r;out.depth=bitcast<f32>(r.y);return out;
}
)");
    auto compositionFragment=fragment;compositionFragment.module=compositionShader;
    auto compDesc=hd;compDesc.layout=nullptr;compDesc.vertex.module=compositionShader;compDesc.vertex.bufferCount=0;compDesc.vertex.buffers=nullptr;compDesc.fragment=&compositionFragment;
    auto composition=wgpuDeviceCreateRenderPipeline(d.device,&compDesc);
    using V=hybrid_reference::V;
    std::vector<std::vector<V>> cases={
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1}},
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{.25,.25,.5,1},{-.25,-.25,.5,1},{.25,.25,.5,1},{-.25,.25,.5,1}},
      {{-.4,-.25,-.25,1},{.4,-.25,.5,1},{0,.4,.5,1}},
      {{-.4,-.25,1.25,1},{.4,-.25,.5,1},{0,.4,.5,1}},
      {{-1.25,-.25,.5,1},{-.75,-.25,.5,1},{-.75,.25,.5,1}},
      {{1.25,-.25,.5,1},{.75,-.25,.5,1},{.75,.25,.5,1}},
      {{-.25,1.25,.5,1},{-.25,.75,.5,1},{.25,.75,.5,1}},
      {{-.25,-1.25,.5,1},{-.25,-.75,.5,1},{.25,-.75,.5,1}},
      {{-.25,-.25,.5,1},{0,0,.5,1},{.25,.25,.5,1}},
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1},{-.25,-.25,.25,1},{.25,-.25,.25,1},{0,.25,.25,1}},
      {},
      {{-.3,-.3,.2,1},{.3,-.3,.8,1},{0,.3,.4,1}},
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1}},
      {{-.25,-.25,.25,1},{.25,-.25,.25,1},{0,.25,.25,1},{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1}},
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1},{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1}},
      // Near-coplanar depth competition, one binary32 ULP at depth .5.
      {{-.25,-.25,.500000059604644775390625,1},{.25,-.25,.500000059604644775390625,1},{0,.25,.500000059604644775390625,1},{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1}},
      {{-.25,-.25,.5,1},{.25,-.25,.5,1},{0,.25,.5,1},{-.25,-.25,.500000059604644775390625,1},{.25,-.25,.500000059604644775390625,1},{0,.25,.500000059604644775390625,1}},
      {{-.0625,-.0625,.5,1},{.0625,-.0625,.5,1},{-.0625,.0625,.5,1}},
    };
    if(clippedMaterial) {
        // Nonconstant homogeneous W, using the unchanged production admission.
        cases.push_back({{-.3,-.2,-.25,1},{.3,-.2,.5,1},{0,.3,.5,1}});
        cases.push_back({{-.3,-.2,1.25,1},{.3,-.2,.5,1},{0,.3,.5,1}});
        // Adjacent clipped polygons retain distinct source normal/tangent/UV
        // domains at their shared edge. Both must really execute compute.
        cases.push_back({{-.4,-.25,-.25,1},{.4,-.25,.5,1},{0,.4,.5,1},
                         {.4,-.25,.5,1},{.5,.4,-.25,1},{0,.4,.5,1}});
        // Odd viewport: rightmost visible quad's helper lies beyond width15.
        cases.push_back({{1.25,-.25,.5,1},{.75,-.25,.5,1},{.75,.25,.5,1}});
    }
    // Thousands of competing real raster fragments, including deterministic ties.
    for(unsigned i=0;i<2048;i++)for(const V& v:std::array<V,3>{V{-.25,-.25,.25+double(i%13)/128,1},V{.25,-.25,.25+double(i%13)/128,1},V{0,.25,.25+double(i%13)/128,1}})cases[12].push_back(v);
    unsigned depthMismatches=0,materialFailures=0;
    for(unsigned c=0;c<cases.size();c++) {
        const auto& triangles=cases[c];const unsigned count=triangles.size();auto projected=triangles;
        std::vector<vg::HardwareVertex> vertices(std::max(1u,count));std::vector<std::array<std::uint32_t,4>> refs(std::max(1u,count));
        for(unsigned i=0;i<count;i++){for(unsigned j=0;j<3;j++)vertices[i].position[j]=float(triangles[i][j]);refs[i]={i,0,0,0};}
        vg::GpuSelectionInstance instance{};for(unsigned i=0;i<4;i++)instance.model[i*5]=1;
        std::array<float,24> parameters{};for(unsigned i=0;i<4;i++)parameters[i*5]=1;
        if(c==11 || c==18 || c==19){const auto factor=c==19?.125f:.5f;
            parameters[11]=factor;for(auto& v:projected)v[3]=1+factor*v[2];}
        const unsigned width=c==21?15:16;
        std::uint32_t ints[]={width,16,0,1,0,count,count,1};std::memcpy(parameters.data()+16,ints,sizeof(ints));
        const std::uint32_t args[]={count,1,0,0};
        auto vb=d.buffer(vertices.size()*56,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst|WGPUBufferUsage_Vertex);
        auto rb=d.buffer(refs.size()*16,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst);
        auto ib=d.buffer(sizeof(instance),WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst);
        auto vis=d.buffer(16*16*8,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);
        auto ab=d.buffer(16,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst);
        auto config=d.buffer(96,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst);
        auto records=d.buffer(std::max(1u,count/3)*sizeof(vg::HybridTriangleRecord),WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);
        auto hardwareWork=d.buffer(16+std::max(1u,count)*4+(count/3)*8,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_Indirect);
        wgpuQueueWriteBuffer(d.queue,vb,0,vertices.data(),vertices.size()*56);wgpuQueueWriteBuffer(d.queue,rb,0,refs.data(),refs.size()*16);
        wgpuQueueWriteBuffer(d.queue,ib,0,&instance,sizeof(instance));wgpuQueueWriteBuffer(d.queue,ab,0,args,16);wgpuQueueWriteBuffer(d.queue,config,0,parameters.data(),96);
        auto hwLayout=wgpuRenderPipelineGetBindGroupLayout(hardware,0);
        WGPUBindGroupEntry hwEntry{};hwEntry.binding=0;hwEntry.buffer=config;hwEntry.size=64;
        WGPUBindGroupDescriptor hwDesc{};hwDesc.layout=hwLayout;hwDesc.entryCount=1;hwDesc.entries=&hwEntry;
        auto hwGroup=wgpuDeviceCreateBindGroup(d.device,&hwDesc);
        const WGPUBuffer buffers[]={vb,rb,ib,vis,ab,config,records,hardwareWork};std::array<WGPUBindGroupEntry,8> entries{};
        for(unsigned i=0;i<8;i++){entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=wgpuBufferGetSize(buffers[i]);}
        WGPUBindGroupDescriptor bg{};bg.layout=layout;bg.entryCount=8;bg.entries=entries.data();auto binding=wgpuDeviceCreateBindGroup(d.device,&bg);
        auto encoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
        for(auto p:{clear,raster}) {auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,p);
            wgpuComputePassEncoderSetBindGroup(pass,0,binding,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(pass,p==clear?4:std::max(1u,(count/3+63)/64),1,1);
            wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);}
        for(auto pipeline:{compactBlocks,compact,compactEmit}) {auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,pipeline);
            wgpuComputePassEncoderSetBindGroup(pass,0,binding,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(pass,pipeline==compact?1:std::max(1u,(count/3+63)/64),1,1);
            wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);}
        WGPUTextureDescriptor td{};td.dimension=WGPUTextureDimension_2D;td.size={16,16,1};td.mipLevelCount=1;td.sampleCount=1;
        td.format=WGPUTextureFormat_RG32Uint;td.usage=WGPUTextureUsage_RenderAttachment|WGPUTextureUsage_CopySrc;
        auto target=wgpuDeviceCreateTexture(d.device,&td);auto targetView=wgpuTextureCreateView(target,nullptr);
        td.format=WGPUTextureFormat_Depth32Float;td.usage=WGPUTextureUsage_RenderAttachment;
        auto depthTarget=wgpuDeviceCreateTexture(d.device,&td);auto depthView=wgpuTextureCreateView(depthTarget,nullptr);
        WGPURenderPassColorAttachment ca{};ca.view=targetView;ca.loadOp=WGPULoadOp_Clear;ca.storeOp=WGPUStoreOp_Store;ca.clearValue={double(UINT32_MAX),double(UINT32_MAX),0,0};
        ca.depthSlice=WGPU_DEPTH_SLICE_UNDEFINED;
        WGPURenderPassDepthStencilAttachment da{};da.view=depthView;da.depthLoadOp=WGPULoadOp_Clear;da.depthStoreOp=WGPUStoreOp_Store;da.depthClearValue=1;
        WGPURenderPassDescriptor rp{};rp.colorAttachmentCount=1;rp.colorAttachments=&ca;rp.depthStencilAttachment=&da;
        auto pass=wgpuCommandEncoderBeginRenderPass(encoder,&rp);wgpuRenderPassEncoderSetPipeline(pass,hardware);
        wgpuRenderPassEncoderSetViewport(pass,0,0,float(width),16,0,1);
        wgpuRenderPassEncoderSetBindGroup(pass,0,hwGroup,0,nullptr);
        wgpuRenderPassEncoderSetVertexBuffer(pass,0,vb,0,WGPU_WHOLE_SIZE);wgpuRenderPassEncoderDraw(pass,count,1,0,0);
        wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);
        auto hardwareRead=d.buffer(16*256,WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc);
        WGPUTexelCopyTextureInfo src{};src.texture=target;
        WGPUTexelCopyBufferInfo dst{};dst.buffer=hardwareRead;dst.layout.bytesPerRow=256;dst.layout.rowsPerImage=16;
        const WGPUExtent3D extent={16,16,1};wgpuCommandEncoderCopyTextureToBuffer(encoder,&src,&dst,&extent);
        d.submit(encoder);const auto actual=d.read(vis);const auto hw=d.read(hardwareRead);const auto expected=hybrid_reference::raster(projected,width,16);
        const auto unsnapped=hybrid_reference::raster(projected,width,16,false);
        const auto ownerRecords=d.read(records);
        if(clippedMaterial && ((c>=2 && c<=7) || c>=18 || (profileMaterial && c==0))) {
            // Textured positive-fan diagnostic, separate from the ordinary depth
            // test and never a substitute for same-cut production qualification.
            const std::array<WGPUBuffer,8> materialBuffers={vb,rb,ib,vis,ab,config,records,hardwareWork};
            // Populate distinct source UV domains and actual normal/tangent data.
            // Native witness for case2 at scale1 gives lambda≈5.65931.
            // Values around 2^-5.65931 straddle the mip0/minification boundary;
            // these are diagnostic fixture inputs, not changed promotion limits.
            std::array<float,11> scales={.015625f,.0625f,.25f,1.0f,2.0f,4.0f,
                .019786f*.99f,.019786f*.9999f,.019786f,.019786f*1.0001f,.019786f*1.01f};
            if(perturbedMaterial)for(auto& scale:scales)scale*=1.00013f;
            for(unsigned scale=0;scale<scales.size();scale++)for(unsigned sampler=0;sampler<3;sampler++) {
              if(materialField && !(c==2 && scale==7 && sampler==0))continue;
              if(profileMaterial && !((c==0 || c==2) && scale==3 && sampler==0))continue;
              if(std::getenv("DWARF_VG_CLIPPED_UV_PROBE") && !(c==2 && scale==7 && sampler==0))continue;
              for(unsigned i=0;i<count;i++) {
                vertices[i].normal[2]=1;vertices[i].tangent[0]=1;vertices[i].tangent[3]=1;
                vertices[i].uv[0]=float(i==1)*2.3f*scales[scale];vertices[i].uv[1]=float(i==2)*1.7f*scales[scale];
                vertices[i].uv1[0]=.125f+float(i==2)*.75f*scales[scale];vertices[i].uv1[1]=.25f+float(i==1)*1.5f*scales[scale];
                if(i>=3) {
                    const auto local=i%3;
                    vertices[i].normal[0]=.3f;vertices[i].normal[2]=.9539392f;
                    vertices[i].tangent[0]=.9539392f;vertices[i].tangent[2]=-.3f;vertices[i].tangent[3]=-1;
                    vertices[i].uv[0]=-.3f+float(local==2)*1.7f*scales[scale];
                    vertices[i].uv[1]=3.0f+float(local==1)*2.3f*scales[scale];
                    vertices[i].uv1[0]=2.125f+float(local==1)*.75f*scales[scale];
                    vertices[i].uv1[1]=-.25f+float(local==2)*1.5f*scales[scale];
                }
              }
              wgpuQueueWriteBuffer(d.queue,vb,0,vertices.data(),vertices.size()*56);
              materialFailures+=clippedMaterialFixture(d,source,materialBuffers,parameters,ownerRecords,actual,vertices,c,sampler,scale,materialField,profileMaterial);
            }
        }
        const auto work=d.read(hardwareWork);std::vector<std::uint32_t> expectedHardware;
        for(unsigned triangle=0;triangle<count/3;triangle++)if(ownerRecords[triangle*84+80]!=1)
            for(unsigned j=0;j<3;j++)expectedHardware.push_back(triangle*3+j);
        check(work[0]==expectedHardware.size() && work[1]==1 && work[2]==0 && work[3]==0,"stable compact indirect arguments");
        check(std::equal(expectedHardware.begin(),expectedHardware.end(),work.begin()+4),"stable compact source identities/order");
        for(unsigned triangle=0;triangle<count/3;triangle++)check(ownerRecords[triangle*84+83]==1,"classification record was not published with runtime layout1");
        unsigned covered=0,hardwareSnappedMax=0,hardwareUnsnappedMax=0;
        for(unsigned i=0;i<expected.size();i++) {
            if(actual[i*2]!=expected[i].id){std::cerr<<"case="<<c<<" pixel="<<i<<" GPUid="<<actual[i*2]<<" CPUid="<<expected[i].id<<'\n';throw std::runtime_error("coverage/reference mismatch");}
            const auto at=(i/width)*64+(i%width)*2;
            if(actual[i*2]!=hw[at]){std::cerr<<"case="<<c<<" pixel="<<i<<" compute="<<actual[i*2]<<" hardware="<<hw[at]<<'\n';throw std::runtime_error("hardware/compute coverage mismatch");}
            if(expected[i].id!=UINT32_MAX){covered++;auto z=std::bit_cast<std::uint32_t>(expected[i].depth);auto az=actual[i*2+1];
                check(az>= (z>8?z-8:0) && az<=z+8,"binary32 depth outside eight-ULP reference interval");}
            if(expected[i].id!=UINT32_MAX){const auto a=actual[i*2+1],b=hw[at+1];
                const auto snappedBits=std::bit_cast<std::uint32_t>(expected[i].depth),unsnappedBits=std::bit_cast<std::uint32_t>(unsnapped[i].depth);
                hardwareSnappedMax=std::max(hardwareSnappedMax,b>snappedBits?b-snappedBits:snappedBits-b);
                hardwareUnsnappedMax=std::max(hardwareUnsnappedMax,b>unsnappedBits?b-unsnappedBits:unsnappedBits-b);
                if(a>b?a-b>8:b-a>8){depthMismatches++;std::cerr<<"case="<<c<<" pixel="<<i<<" compute-depth="<<std::bit_cast<float>(a)<<" hardware-depth="<<std::bit_cast<float>(b)<<" ULP="<<(a>b?a-b:b-a)<<'\n';}}
        }
        std::cout<<"CASE "<<c<<" coverage="<<covered<<" CPU/compute/hardware coverage pass\n";
        std::cout<<"DEPTH_MODELS "<<c<<" hardware_vs_snapped_max_ulp="<<hardwareSnappedMax<<" hardware_vs_unsnapped_max_ulp="<<hardwareUnsnappedMax<<'\n';
        if(c==9 || c==13 || c==14 || c==15 || c==16) {
            // Compute owns triangle 0 only; hardware owns triangle 1 only.
            // Resolve writes real Depth24Plus before the hardware draw. Neither
            // path paints an unconditional color overlay or duplicates geometry.
            const std::uint32_t partial[]={3,1,0,0};wgpuQueueWriteBuffer(d.queue,ab,0,partial,16);
            auto mixedEncoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
            for(auto pipeline:{clear,raster}) {auto cp=wgpuCommandEncoderBeginComputePass(mixedEncoder,nullptr);wgpuComputePassEncoderSetPipeline(cp,pipeline);
                wgpuComputePassEncoderSetBindGroup(cp,0,binding,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(cp,pipeline==clear?4:1,1,1);
                wgpuComputePassEncoderEnd(cp);wgpuComputePassEncoderRelease(cp);}
            td.format=TestSceneDepthFormat();td.usage=WGPUTextureUsage_RenderAttachment;auto mixedDepth=wgpuDeviceCreateTexture(d.device,&td);
            auto mixedDepthView=wgpuTextureCreateView(mixedDepth,nullptr);da.view=mixedDepthView;
            auto compLayout=wgpuRenderPipelineGetBindGroupLayout(composition,0);WGPUBindGroupEntry ve{};ve.buffer=vis;ve.size=16*16*8;
            WGPUBindGroupDescriptor cd{};cd.layout=compLayout;cd.entryCount=1;cd.entries=&ve;auto compGroup=wgpuDeviceCreateBindGroup(d.device,&cd);
            auto mixedPass=wgpuCommandEncoderBeginRenderPass(mixedEncoder,&rp);wgpuRenderPassEncoderSetPipeline(mixedPass,composition);
            wgpuRenderPassEncoderSetBindGroup(mixedPass,0,compGroup,0,nullptr);wgpuRenderPassEncoderDraw(mixedPass,3,1,0,0);
            wgpuRenderPassEncoderSetPipeline(mixedPass,hardware24);wgpuRenderPassEncoderSetBindGroup(mixedPass,0,hwGroup,0,nullptr);
            wgpuRenderPassEncoderSetVertexBuffer(mixedPass,0,vb,0,WGPU_WHOLE_SIZE);wgpuRenderPassEncoderDraw(mixedPass,3,1,3,0);
            wgpuRenderPassEncoderEnd(mixedPass);wgpuRenderPassEncoderRelease(mixedPass);
            wgpuCommandEncoderCopyTextureToBuffer(mixedEncoder,&src,&dst,&extent);d.submit(mixedEncoder);
            const auto mixed=d.read(hardwareRead);for(unsigned i=0;i<expected.size();i++)check(mixed[(i/16)*64+(i%16)*2]==expected[i].id,"Depth24Plus mixed-path foreground/empty/tie mismatch");
            std::cout<<"MIXED "<<c<<" exclusive ownership / Depth24Plus foreground pass\n";
            wgpuBindGroupRelease(compGroup);wgpuBindGroupLayoutRelease(compLayout);wgpuTextureViewRelease(mixedDepthView);wgpuTextureRelease(mixedDepth);
        }
        wgpuBufferRelease(hardwareRead);wgpuTextureViewRelease(targetView);wgpuTextureViewRelease(depthView);wgpuTextureRelease(target);wgpuTextureRelease(depthTarget);
        wgpuBindGroupRelease(hwGroup);wgpuBindGroupLayoutRelease(hwLayout);
        wgpuBindGroupRelease(binding);for(auto b:buffers)wgpuBufferRelease(b);
    }
    check(!d.errors,"unexplained GPU validation errors");
    wgpuComputePipelineRelease(clear);wgpuComputePipelineRelease(raster);wgpuPipelineLayoutRelease(pipelineLayout);wgpuBindGroupLayoutRelease(layout);
    wgpuComputePipelineRelease(compact);wgpuComputePipelineRelease(compactBlocks);wgpuComputePipelineRelease(compactEmit);wgpuShaderModuleRelease(compactShader);
    wgpuShaderModuleRelease(clearShader);wgpuShaderModuleRelease(rasterShader);
    wgpuRenderPipelineRelease(hardware);wgpuShaderModuleRelease(hardwareShader);
    wgpuRenderPipelineRelease(hardware24);wgpuRenderPipelineRelease(composition);wgpuShaderModuleRelease(compositionShader);
    wgpuPipelineLayoutRelease(commonHardwarePipelineLayout);wgpuBindGroupLayoutRelease(commonHardwareLayout);
    check(depthMismatches==0,"compute/hardware interpolated depth exceeds eight ULPs");
    check(materialFailures==0,"strict clipped-fan PBR color/depth comparison failed");
    std::cout<<"PASS actual clipped GPU visibility/CPU reference; full hybrid qualification remains separate\n";return 0;
}catch(const Unsupported& e){std::cerr<<e.what()<<'\n';return 1;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
