#pragma once
#include <filesystem>
#include <fstream>
// Diagnostic repeated-work attribution, NOT production-frame stage timings.
template<class Device>
void profileHybridMaterial(Device& d,const std::string& source,
                           WGPURenderPipelineDescriptor description,
                           WGPURenderPipeline hardware,WGPURenderPipeline resolve,WGPURenderPipeline clipped,
                           const std::array<WGPUBindGroup,4>& groups,unsigned width,unsigned height,unsigned vertices,unsigned fixture) {
    const char* output=std::getenv("DWARF_VG_CLIPPED_EVIDENCE");check(output,"material profiling requires a new evidence root");
    const auto path=std::filesystem::path(output)/("material-cost-"+std::to_string(fixture)+".csv");
    check(!std::filesystem::exists(path),"preserve previous material profiling");
    auto module=d.shader(source+R"(
@fragment fn profile_flat()->@location(0) vec4f { return vec4f(1); }
@fragment fn profile_compose(@builtin(position) p:vec4f)->HybridOutput {
 let xy=vec2u(p.xy);if(any(xy>=hybrid.dimensions.xy)){discard;}
 let key=visibility[xy.y*hybrid.dimensions.x+xy.x];
 if(key.x==0u || key.x==0xffffffffu || key.y>=0x3f800000u){discard;}
 var out:HybridOutput;out.color=vec4f(1);out.depth=bitcast<f32>(key.y);return out;
})");
    auto fragment=*description.fragment;fragment.module=module;description.fragment=&fragment;
    description.vertex.module=module;description.vertex.entryPoint={"fixture_hardware",16};
    fragment.entryPoint={"profile_flat",12};auto flat=wgpuDeviceCreateRenderPipeline(d.device,&description);
    description.fragment=nullptr;auto depthOnly=wgpuDeviceCreateRenderPipeline(d.device,&description);
    description.fragment=&fragment;description.vertex.entryPoint={"hybrid_fullscreen",17};
    fragment.entryPoint={"profile_compose",15};auto compose=wgpuDeviceCreateRenderPipeline(d.device,&description);
    WGPUTextureDescriptor texture{};texture.dimension=WGPUTextureDimension_2D;texture.size={16,16,1};
    texture.mipLevelCount=1;texture.sampleCount=1;texture.format=WGPUTextureFormat_RGBA8Unorm;
    texture.usage=WGPUTextureUsage_RenderAttachment;auto color=wgpuDeviceCreateTexture(d.device,&texture);
    auto cv=wgpuTextureCreateView(color,nullptr);texture.format=TestSceneDepthFormat();
    auto depth=wgpuDeviceCreateTexture(d.device,&texture);auto zv=wgpuTextureCreateView(depth,nullptr);
    WGPUQuerySetDescriptor qd{};qd.type=WGPUQueryType_Timestamp;qd.count=2;
    auto queries=wgpuDeviceCreateQuerySet(d.device,&qd);
    auto results=d.buffer(256,WGPUBufferUsage_QueryResolve|WGPUBufferUsage_CopySrc);
    std::ofstream csv(path);csv<<"variant,sample,repetitions,elapsed_ns,per_repetition_ms,fixture,viewport_pixels\n";
    const std::array<const char*,7> names={"empty-pass-clear","hardware-depth-only","hardware-flat-fragment","hardware-production-pbr",
        "visibility-native-depth-compose","legacy-fullscreen-material-resolve","native-material-resolve"};
    constexpr unsigned repetitions=128,samples=32;
    for(unsigned variant=0;variant<names.size();++variant)for(unsigned sample=0;sample<samples+4;++sample) {
        auto encoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
        for(unsigned iteration=0;iteration<repetitions;++iteration) {
            WGPURenderPassColorAttachment ca{};ca.view=cv;ca.depthSlice=WGPU_DEPTH_SLICE_UNDEFINED;
            ca.loadOp=WGPULoadOp_Clear;ca.storeOp=WGPUStoreOp_Store;
            WGPURenderPassDepthStencilAttachment da{};da.view=zv;da.depthLoadOp=WGPULoadOp_Clear;da.depthStoreOp=WGPUStoreOp_Store;da.depthClearValue=1;
            WGPUPassTimestampWrites writes{};writes.querySet=queries;
            writes.beginningOfPassWriteIndex=iteration==0?0:WGPU_QUERY_SET_INDEX_UNDEFINED;
            writes.endOfPassWriteIndex=iteration+1==repetitions?1:WGPU_QUERY_SET_INDEX_UNDEFINED;
            WGPURenderPassDescriptor passDesc{};passDesc.colorAttachmentCount=variant==1?0:1;
            passDesc.colorAttachments=variant==1?nullptr:&ca;passDesc.depthStencilAttachment=&da;
            if(iteration==0 || iteration+1==repetitions)passDesc.timestampWrites=&writes;
            auto pass=wgpuCommandEncoderBeginRenderPass(encoder,&passDesc);
            if(variant) {
                const WGPURenderPipeline pipelines[]={nullptr,depthOnly,flat,hardware,compose,resolve,clipped};
                wgpuRenderPassEncoderSetPipeline(pass,pipelines[variant]);wgpuRenderPassEncoderSetViewport(pass,0,0,float(width),float(height),0,1);
                for(unsigned i=0;i<4;++i)wgpuRenderPassEncoderSetBindGroup(pass,i,groups[i],0,nullptr);
                wgpuRenderPassEncoderDraw(pass,variant==4 || variant==5?3:vertices,1,0,0);
            }
            wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);
        }
        wgpuCommandEncoderResolveQuerySet(encoder,queries,0,2,results,0);d.submit(encoder);
        const auto words=d.read(results);const auto first=std::uint64_t(words[0])+(std::uint64_t(words[1])<<32);
        const auto last=std::uint64_t(words[2])+(std::uint64_t(words[3])<<32);
        check(last>=first && !d.errors,"material profiling GPU validation/timestamp failure");
        if(sample>=4)csv<<names[variant]<<','<<sample-4<<','<<repetitions<<','<<last-first<<','
            <<double(last-first)/repetitions/1e6<<','<<fixture<<','<<width*height<<'\n';
    }
    check(bool(csv),"material cost evidence write failed");
    wgpuBufferRelease(results);wgpuQuerySetRelease(queries);
    for(auto pipeline:{flat,depthOnly,compose})wgpuRenderPipelineRelease(pipeline);
    wgpuShaderModuleRelease(module);wgpuTextureViewRelease(cv);wgpuTextureViewRelease(zv);wgpuTextureRelease(color);wgpuTextureRelease(depth);
}
