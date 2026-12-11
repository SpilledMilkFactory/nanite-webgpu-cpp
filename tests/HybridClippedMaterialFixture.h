#pragma once
// Native diagnostic only. Uses the unchanged production PBR body and actual
// production hybrid resolve; never supplies pixels or geometry to the engine.
#include <filesystem>
#include <fstream>

template<class Device>
unsigned clippedMaterialFixture(Device& d, const nanite_webgpu::HybridShaderSources& source,
                            const std::array<WGPUBuffer,8>& buffers,
                            const std::array<float,24>& parameters,
                            const std::vector<std::uint32_t>& records,
                            const std::vector<std::uint32_t>& visibility,
                            const std::vector<nanite_webgpu::HardwareVertex>& vertices,
                            unsigned fixture, unsigned samplerMode, unsigned scaleIndex,unsigned diagnosticField=0,bool profile=false) {
    const auto width=std::bit_cast<std::uint32_t>(parameters[16]);
    const auto height=std::bit_cast<std::uint32_t>(parameters[17]);
    check(width>0 && width<=16 && height==16,"bounded clipped fixture viewport");
    auto renderSource=source.render+R"(
@vertex fn fixture_hardware(@builtin(vertex_index) id:u32)->VertexOut {
 return hybrid_vertex_data(id);
}
)";
    if(const char* domain=std::getenv("DWARF_VG_CLIPPED_UV_DOMAIN")) {
        const std::string mode=domain;
        check(mode=="original-snapped" || mode=="original-unsnapped","unknown original-plane diagnostic");
        for(const auto* uv:{"uv","uv1"})for(const auto* weights:{"w","left.weights","right.weights","top.weights","bottom.weights"}) {
            const std::string a="a."+std::string(uv),b="b."+std::string(uv),c="c."+std::string(uv),w=weights;
            const std::string before=a+"+("+b+"-"+a+")*"+w+".y+("+c+"-"+a+")*"+w+".z";
            const auto at=renderSource.find(before);check(at!=std::string::npos,"UV domain diagnostic contract");
            const std::string pixel=w=="w"?"pixel.xy":w=="right.weights"?"origin+vec2f(1,0)":w=="bottom.weights"?"origin+vec2f(0,1)":"origin";
            renderSource.replace(at,before.size(),"fixture_original_uv(a.clipPos,b.clipPos,c.clipPos,"+pixel+","+a+","+b+","+c+")");
        }
        renderSource+=R"(
fn fixture_original_uv(va:vec4f,vb:vec4f,vc:vec4f,p:vec2f,ua:vec2f,ub:vec2f,uc:vec2f)->vec2f {
 var a=hybrid_screen(va);var b=hybrid_screen(vb);var c=hybrid_screen(vc);
)";
        if(mode=="original-snapped")renderSource+="a=round(a*256.0)/256.0;b=round(b*256.0)/256.0;c=round(c*256.0)/256.0;";
        renderSource+=R"(
 let lambda=vec3f(hybrid_edge(b,c,p),hybrid_edge(c,a,p),hybrid_edge(a,b,p))/hybrid_edge(a,b,c);
 let n=lambda/vec3f(va.w,vb.w,vc.w);let weights=n/dot(n,vec3f(1));
 return ua+(ub-ua)*weights.y+(uc-ua)*weights.z;
}
)";
    }
    if(const char* algorithm=std::getenv("DWARF_VG_CLIPPED_UV_ALGORITHM")) {
        // Numerical investigation only. Apply the same general expression at
        // every sample/helper and both UV sets; never inject captured values.
        const std::string mode=algorithm;
        check(mode=="fma" || mode=="reverse-fma" || mode=="weighted" || mode=="weighted-fma",
              "unknown UV arithmetic diagnostic");
        for(const auto* uv:{"uv","uv1"})for(const auto* weights:{"w","left.weights","right.weights","top.weights","bottom.weights"}) {
            const std::string a="a."+std::string(uv),b="b."+std::string(uv),c="c."+std::string(uv),w=weights;
            const std::string before=a+"+("+b+"-"+a+")*"+w+".y+("+c+"-"+a+")*"+w+".z";
            const auto at=renderSource.find(before);check(at!=std::string::npos,"UV arithmetic diagnostic contract");
            std::string after;
            if(mode=="fma")after="fma("+c+"-"+a+",vec2f("+w+".z),fma("+b+"-"+a+",vec2f("+w+".y),"+a+"))";
            else if(mode=="reverse-fma")after="fma("+b+"-"+a+",vec2f("+w+".y),fma("+c+"-"+a+",vec2f("+w+".z),"+a+"))";
            else if(mode=="weighted")after="("+a+"*"+w+".x+"+b+"*"+w+".y)+"+c+"*"+w+".z";
            else after="fma("+c+",vec2f("+w+".z),fma("+b+",vec2f("+w+".y),"+a+"*"+w+".x))";
            renderSource.replace(at,before.size(),after);
        }
    }
    if(const char* replay=std::getenv("DWARF_VG_CLIPPED_REPLAY_UV1");replay && fixture==2 && scaleIndex==7 && samplerMode==0) {
        check(std::string_view(replay)=="captured-7-9","unknown bounded UV1 causal replay");
        // Explicit diagnostic only: captured native field3/4 bits at the single
        // failing sample. This is not a production correction or qualification.
        const std::string before="var out:HybridOutput;out.color=hybrid_shade(v,polygon.front,dx,dy,dx1,dy1);";
        const auto at=renderSource.find(before);check(at!=std::string::npos,"UV1 causal replay contract changed");
        renderSource.replace(at,before.size(),R"(
var replayV=v;
if(all(vec2u(pixel.xy)==vec2u(7,9))){replayV.uv1=vec2f(bitcast<f32>(0x3e0175c8u),bitcast<f32>(0x3e85adffu));}
var out:HybridOutput;out.color=hybrid_shade(replayV,polygon.front,dx,dy,dx1,dy1);
)");
    }
    if(const char* variant=std::getenv("DWARF_VG_CLIPPED_INTERPOLATION")) {
        check(std::string_view(variant)=="clip-first","unknown clipped interpolation diagnostic");
        auto replace=[&](const std::string& before,const std::string& after) {
            const auto at=renderSource.find(before);check(at!=std::string::npos,"clipped interpolation diagnostic shader contract");
            renderSource.replace(at,before.size(),after);
        };
        for(const auto* uv:{"uv","uv1"}) {
            const std::string name=uv;
            const auto value=[&](const std::string& where) {
                return "fixture_clipped_uv(polygon,sample.fan,"+where+",a."+name+",b."+name+",c."+name+")";
            };
            replace("v."+name+"=a."+name+"+(b."+name+"-a."+name+")*w.y+(c."+name+"-a."+name+")*w.z", "v."+name+"="+value("pixel.xy"));
            for(const auto& row:std::array<std::array<const char*,3>,4>{{{"Left","left","origin"},{"Top","top","origin"},
                {"Right","right","origin+vec2f(1,0)"},{"Bottom","bottom","origin+vec2f(0,1)"}}}) {
                replace("let "+name+row[0]+"=a."+name+"+(b."+name+"-a."+name+")*"+row[1]+".weights.y+(c."+name+"-a."+name+")*"+row[1]+".weights.z;",
                        "let "+name+row[0]+"="+value(row[2])+";");
            }
        }
        renderSource+=R"(
// DIAGNOSTIC alternative: evaluate attributes at clipped vertices first.
fn fixture_clipped_uv(p:HybridPolygon,fan:u32,pixel:vec2f,ua:vec2f,ub:vec2f,uc:vec2f)->vec2f {
 let a=round(hybrid_screen(p.vertices[0])*256.0)/256.0;
 let b=round(hybrid_screen(p.vertices[fan])*256.0)/256.0;
 let c=round(hybrid_screen(p.vertices[fan+1u])*256.0)/256.0;
 let lambda=vec3f(hybrid_edge(b,c,pixel),hybrid_edge(c,a,pixel),hybrid_edge(a,b,pixel))/hybrid_edge(a,b,c);
 let n=lambda/vec3f(p.vertices[0].w,p.vertices[fan].w,p.vertices[fan+1u].w);let weights=n/dot(n,vec3f(1));
 let va=ua+(ub-ua)*p.barycentrics[0].y+(uc-ua)*p.barycentrics[0].z;
 let vb=ua+(ub-ua)*p.barycentrics[fan].y+(uc-ua)*p.barycentrics[fan].z;
 let vc=ua+(ub-ua)*p.barycentrics[fan+1u].y+(uc-ua)*p.barycentrics[fan+1u].z;
 return va+(vb-va)*weights.y+(vc-va)*weights.z;
}
)";
    }
    auto shader=d.shader(renderSource);
    std::array<WGPUBindGroupLayoutEntry,12> materialEntries{};
    for(unsigned i=0;i<12;i++) {
        auto& e=materialEntries[i];e.binding=i;e.visibility=WGPUShaderStage_Vertex|WGPUShaderStage_Fragment;
        if(i==0 || i==11)e.buffer.type=WGPUBufferBindingType_Uniform;
        else if(i%2)e.sampler.type=WGPUSamplerBindingType_Filtering;
        else {e.texture.sampleType=WGPUTextureSampleType_Float;e.texture.viewDimension=WGPUTextureViewDimension_2D;}
    }
    auto makeLayout=[&](const auto& entries) {
        WGPUBindGroupLayoutDescriptor desc{};desc.entryCount=entries.size();desc.entries=entries.data();
        return wgpuDeviceCreateBindGroupLayout(d.device,&desc);
    };
    auto materialLayout=makeLayout(materialEntries);
    std::array<WGPUBindGroupLayoutEntry,2> lightEntries{};
    lightEntries[0].visibility=WGPUShaderStage_Fragment;lightEntries[0].buffer.type=WGPUBufferBindingType_Uniform;
    lightEntries[1].binding=1;lightEntries[1].visibility=WGPUShaderStage_Fragment;
    lightEntries[1].texture.sampleType=WGPUTextureSampleType_Float;lightEntries[1].texture.viewDimension=WGPUTextureViewDimension_2DArray;
    auto lightLayout=makeLayout(lightEntries);
    std::array<WGPUBindGroupLayoutEntry,0> emptyEntries{};auto emptyLayout=makeLayout(emptyEntries);
    std::array<WGPUBindGroupLayoutEntry,7> pullingEntries{};
    for(unsigned i=0;i<7;i++) {
        pullingEntries[i].binding=i;pullingEntries[i].visibility=WGPUShaderStage_Vertex|WGPUShaderStage_Fragment;
        pullingEntries[i].buffer.type=i==5?WGPUBufferBindingType_Uniform:WGPUBufferBindingType_ReadOnlyStorage;
    }
    auto pullingLayout=makeLayout(pullingEntries);
    const WGPUBindGroupLayout layouts[]={materialLayout,lightLayout,emptyLayout,pullingLayout};
    WGPUPipelineLayoutDescriptor pld{};pld.bindGroupLayoutCount=4;pld.bindGroupLayouts=layouts;
    auto pipelineLayout=wgpuDeviceCreatePipelineLayout(d.device,&pld);
    WGPUColorTargetState target{};target.format=WGPUTextureFormat_RGBA8Unorm;target.writeMask=WGPUColorWriteMask_All;
    WGPUFragmentState fragment{};fragment.module=shader;fragment.entryPoint={"fragment_shader_main",20};fragment.targetCount=1;fragment.targets=&target;
    WGPUDepthStencilState depth{};depth.format=TestSceneDepthFormat();
    depth.depthCompare=WGPUCompareFunction_Less;depth.depthWriteEnabled=WGPUOptionalBool_True;
    WGPURenderPipelineDescriptor desc{};desc.layout=pipelineLayout;desc.vertex.module=shader;
    desc.vertex.entryPoint={"fixture_hardware",16};desc.fragment=&fragment;desc.depthStencil=&depth;
    desc.primitive.topology=WGPUPrimitiveTopology_TriangleList;desc.primitive.cullMode=WGPUCullMode_None;
    desc.multisample.count=1;desc.multisample.mask=~0u;
    auto hardware=wgpuDeviceCreateRenderPipeline(d.device,&desc);
    desc.vertex.entryPoint={"hybrid_fullscreen",17};fragment.entryPoint={"hybrid_resolve",14};
    auto resolve=wgpuDeviceCreateRenderPipeline(d.device,&desc);
    desc.vertex.entryPoint={"hybrid_native_vertex",20};fragment.entryPoint={"hybrid_native_resolve",21};
    auto clippedResolve=wgpuDeviceCreateRenderPipeline(d.device,&desc);
    std::array<std::uint32_t,52> material{};
    auto set=[&](auto& words,unsigned at,float value){words[at]=std::bit_cast<std::uint32_t>(value);};
    for(unsigned i=0;i<4;i++)set(material,i*5,1);
    for(unsigned i=16;i<20;i++)set(material,i,1);
    set(material,32,.2f);set(material,33,.65f);set(material,34,.5f);set(material,35,.4f);
    set(material,36,.03f);set(material,37,.02f);set(material,38,.01f);
    material[40]=1;material[42]=1;material[43]=31; // opaque PBR, double-sided, all five texture roles
    material[45]=1;material[46]=1;material[47]=1; // distinct UV1 MR/normal/AO
    std::array<float,796> frame{};std::copy_n(parameters.begin(),16,frame.begin());
    frame[16]=.2f;frame[17]=.5f;frame[18]=.8f;frame[19]=1;
    frame[20]=1;frame[21]=.15f;frame[26]=3; // one actual directional light and camera
    frame[30]=-1;for(unsigned i=32;i<36;i++)frame[i]=1;
    std::array<float,640> shadows{}; // no active shadow slots; production lighting still executes
    auto upload=[&](const auto& data) {
        auto b=d.buffer(sizeof(data),WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst);
        wgpuQueueWriteBuffer(d.queue,b,0,data.data(),sizeof(data));return b;
    };
    auto materialBuffer=upload(material),frameBuffer=upload(frame),lightBuffer=upload(shadows);
    WGPUTextureDescriptor texDesc{};texDesc.dimension=WGPUTextureDimension_2D;
    texDesc.size={128,128,1};texDesc.mipLevelCount=8;texDesc.sampleCount=1;
    texDesc.format=WGPUTextureFormat_RGBA8Unorm;texDesc.usage=WGPUTextureUsage_TextureBinding|WGPUTextureUsage_CopyDst;
    std::array<WGPUTexture,2> textures{};std::array<WGPUTextureView,2> views{};
    for(unsigned role=0;role<2;role++) {
        textures[role]=wgpuDeviceCreateTexture(d.device,&texDesc);views[role]=wgpuTextureCreateView(textures[role],nullptr);
        for(unsigned mip=0;mip<8;mip++) {
            const unsigned size=128u>>mip;std::vector<std::uint8_t> pixels(size*size*4);
            for(unsigned y=0;y<size;y++)for(unsigned x=0;x<size;x++) {
                const auto at=(y*size+x)*4;
                pixels[at]=role?std::uint8_t(112+((x+y)%2)*32):std::uint8_t(25+((x+y)%2)*210);
                pixels[at+1]=role?128:std::uint8_t((x*17+mip*29)%256);
                pixels[at+2]=role?242:std::uint8_t((y*29+mip*17)%256);pixels[at+3]=255;
            }
            WGPUTexelCopyTextureInfo dest{};dest.texture=textures[role];dest.mipLevel=mip;
            WGPUTexelCopyBufferLayout copy{};copy.bytesPerRow=size*4;copy.rowsPerImage=size;
            WGPUExtent3D extent{size,size,1};wgpuQueueWriteTexture(d.queue,&dest,pixels.data(),pixels.size(),&copy,&extent);
        }
    }
    texDesc.size={1,1,1};texDesc.mipLevelCount=1;
    auto shadowTexture=wgpuDeviceCreateTexture(d.device,&texDesc);
    WGPUTextureViewDescriptor sv{};sv.dimension=WGPUTextureViewDimension_2DArray;sv.arrayLayerCount=1;sv.mipLevelCount=1;
    auto shadowView=wgpuTextureCreateView(shadowTexture,&sv);
    WGPUSamplerDescriptor samplerDesc{};samplerDesc.addressModeU=WGPUAddressMode_Repeat;
    samplerDesc.addressModeV=WGPUAddressMode_MirrorRepeat;samplerDesc.addressModeW=WGPUAddressMode_ClampToEdge;
    samplerDesc.magFilter=WGPUFilterMode_Linear;samplerDesc.minFilter=WGPUFilterMode_Linear;
    samplerDesc.mipmapFilter=WGPUMipmapFilterMode_Linear;samplerDesc.lodMaxClamp=7;samplerDesc.maxAnisotropy=1;
    if(samplerMode==1) {
        samplerDesc.magFilter=WGPUFilterMode_Nearest;samplerDesc.minFilter=WGPUFilterMode_Nearest;
        samplerDesc.mipmapFilter=WGPUMipmapFilterMode_Nearest;samplerDesc.addressModeU=WGPUAddressMode_ClampToEdge;
        samplerDesc.addressModeV=WGPUAddressMode_Repeat;
    } else if(samplerMode==2) {
        samplerDesc.addressModeU=WGPUAddressMode_MirrorRepeat;samplerDesc.addressModeV=WGPUAddressMode_ClampToEdge;
    }
    auto sampler=wgpuDeviceCreateSampler(d.device,&samplerDesc);
    auto group=[&](WGPUBindGroupLayout layout,const auto& entries) {
        WGPUBindGroupDescriptor bg{};bg.layout=layout;bg.entryCount=entries.size();bg.entries=entries.data();
        return wgpuDeviceCreateBindGroup(d.device,&bg);
    };
    std::array<WGPUBindGroupEntry,12> me{};
    for(unsigned i=0;i<12;i++) {
        me[i].binding=i;
        if(i==0 || i==11){me[i].buffer=i?frameBuffer:materialBuffer;me[i].size=wgpuBufferGetSize(me[i].buffer);}
        else if(i%2)me[i].sampler=sampler;
        else me[i].textureView=views[i==6?1:0];
    }
    auto mg=group(materialLayout,me);
    std::array<WGPUBindGroupEntry,2> le{};le[0].buffer=lightBuffer;le[0].size=sizeof(shadows);le[1].binding=1;le[1].textureView=shadowView;
    auto lg=group(lightLayout,le);
    std::array<WGPUBindGroupEntry,0> ee{};auto eg=group(emptyLayout,ee);
    std::array<WGPUBindGroupEntry,7> pe{};
    for(unsigned i=0;i<7;i++){pe[i].binding=i;pe[i].buffer=buffers[i];pe[i].size=wgpuBufferGetSize(buffers[i]);}
    auto pg=group(pullingLayout,pe);
    std::array<std::vector<std::uint32_t>,2> images;
    std::array<std::vector<std::uint32_t>,2> sampledDepth;
    const auto depthSource=std::string(R"(
@group(0) @binding(0) var source:texture_depth_2d;
@group(0) @binding(1) var<storage,read_write> output:array<f32>;
@compute @workgroup_size(64) fn read_depth(@builtin(global_invocation_id) gid:vec3u) {
 let width=)" )+std::to_string(width)+"u;let height="+std::to_string(height)+R"(u;
 if(gid.x<width*height){output[gid.x]=textureLoad(source,vec2i(i32(gid.x%width),i32(gid.x/width)),0);}
})";
    auto depthShader=d.shader(depthSource);WGPUComputePipelineDescriptor dc{};
    dc.compute.module=depthShader;dc.compute.entryPoint={"read_depth",10};
    auto depthPipeline=wgpuDeviceCreateComputePipeline(d.device,&dc);
    for(unsigned mode=0;mode<2;mode++) {
        texDesc.size={16,16,1};texDesc.format=WGPUTextureFormat_RGBA8Unorm;
        texDesc.usage=WGPUTextureUsage_RenderAttachment|WGPUTextureUsage_CopySrc;
        auto color=wgpuDeviceCreateTexture(d.device,&texDesc);auto cv=wgpuTextureCreateView(color,nullptr);
        texDesc.format=TestSceneDepthFormat();texDesc.usage=WGPUTextureUsage_RenderAttachment|WGPUTextureUsage_TextureBinding;
        auto z=wgpuDeviceCreateTexture(d.device,&texDesc);auto zv=wgpuTextureCreateView(z,nullptr);
        WGPURenderPassColorAttachment ca{};ca.view=cv;ca.depthSlice=WGPU_DEPTH_SLICE_UNDEFINED;
        ca.loadOp=WGPULoadOp_Clear;ca.storeOp=WGPUStoreOp_Store;ca.clearValue={0,0,0,1};
        WGPURenderPassDepthStencilAttachment da{};da.view=zv;da.depthLoadOp=WGPULoadOp_Clear;
        da.depthStoreOp=WGPUStoreOp_Store;da.depthClearValue=1;
        WGPURenderPassDescriptor rp{};rp.colorAttachmentCount=1;rp.colorAttachments=&ca;rp.depthStencilAttachment=&da;
        auto encoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);auto pass=wgpuCommandEncoderBeginRenderPass(encoder,&rp);
        wgpuRenderPassEncoderSetPipeline(pass,mode?clippedResolve:hardware);
        wgpuRenderPassEncoderSetViewport(pass,0,0,float(width),float(height),0,1);
        const WGPUBindGroup groups[]={mg,lg,eg,pg};for(unsigned i=0;i<4;i++)wgpuRenderPassEncoderSetBindGroup(pass,i,groups[i],0,nullptr);
        wgpuRenderPassEncoderDraw(pass,vertices.size(),1,0,0);
        wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);
        auto read=d.buffer(16*256,WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc);
        WGPUTexelCopyTextureInfo from{};from.texture=color;WGPUTexelCopyBufferInfo to{};to.buffer=read;to.layout.bytesPerRow=256;to.layout.rowsPerImage=16;
        WGPUExtent3D extent{16,16,1};wgpuCommandEncoderCopyTextureToBuffer(encoder,&from,&to,&extent);d.submit(encoder);
        images[mode]=d.read(read);wgpuBufferRelease(read);
        // Read through the supported texture_depth_2d interface, never copying
        // or reinterpreting Depth24Plus's implementation-defined physical bits.
        auto depthOutput=d.buffer(width*height*4,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);
        auto depthLayout=wgpuComputePipelineGetBindGroupLayout(depthPipeline,0);
        std::array<WGPUBindGroupEntry,2> de{};de[0].textureView=zv;
        de[1].binding=1;de[1].buffer=depthOutput;de[1].size=width*height*4;
        auto depthGroup=group(depthLayout,de);auto depthEncoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
        auto cp=wgpuCommandEncoderBeginComputePass(depthEncoder,nullptr);wgpuComputePassEncoderSetPipeline(cp,depthPipeline);
        wgpuComputePassEncoderSetBindGroup(cp,0,depthGroup,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(cp,(width*height+63)/64,1,1);
        wgpuComputePassEncoderEnd(cp);wgpuComputePassEncoderRelease(cp);d.submit(depthEncoder);
        sampledDepth[mode]=d.read(depthOutput);wgpuBufferRelease(depthOutput);
        wgpuBindGroupRelease(depthGroup);wgpuBindGroupLayoutRelease(depthLayout);
        if(mode==1 && !diagnosticField && !profile && scaleIndex==10 && samplerMode==2) {
            // The native-assisted material pass must depend on actual compute
            // visibility, not silently become a complete hardware fallback.
            auto cs=d.shader(source.clear);WGPUComputePipelineDescriptor cp{};cp.compute.module=cs;cp.compute.entryPoint={"hybrid_clear",12};
            auto clear=wgpuDeviceCreateComputePipeline(d.device,&cp);auto layout=wgpuComputePipelineGetBindGroupLayout(clear,0);
            std::array<WGPUBindGroupEntry,2> entries{};entries[0].binding=3;entries[0].buffer=buffers[3];entries[0].size=wgpuBufferGetSize(buffers[3]);
            entries[1].binding=5;entries[1].buffer=buffers[5];entries[1].size=96;
            WGPUBindGroupDescriptor bg{};bg.layout=layout;bg.entryCount=2;bg.entries=entries.data();auto binding=wgpuDeviceCreateBindGroup(d.device,&bg);
            auto enc=wgpuDeviceCreateCommandEncoder(d.device,nullptr);auto compute=wgpuCommandEncoderBeginComputePass(enc,nullptr);
            wgpuComputePassEncoderSetPipeline(compute,clear);wgpuComputePassEncoderSetBindGroup(compute,0,binding,0,nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(compute,4,1,1);wgpuComputePassEncoderEnd(compute);wgpuComputePassEncoderRelease(compute);
            auto pass=wgpuCommandEncoderBeginRenderPass(enc,&rp);wgpuRenderPassEncoderSetPipeline(pass,clippedResolve);
            wgpuRenderPassEncoderSetViewport(pass,0,0,float(width),float(height),0,1);
            const WGPUBindGroup groups[]={mg,lg,eg,pg};for(unsigned i=0;i<4;++i)wgpuRenderPassEncoderSetBindGroup(pass,i,groups[i],0,nullptr);
            wgpuRenderPassEncoderDraw(pass,vertices.size(),1,0,0);wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);
            auto emptyRead=d.buffer(16*256,WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc);to.buffer=emptyRead;
            wgpuCommandEncoderCopyTextureToBuffer(enc,&from,&to,&extent);d.submit(enc);
            const auto empty=d.read(emptyRead);
            for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)check((empty[y*64+x]&0xffffffu)==0,"native material resolve ignored empty compute visibility");
            std::cout<<"NATIVE_RESOLVE_EMPTY_VISIBILITY case="<<fixture<<" rgb_pixels=0\n";
            wgpuBufferRelease(emptyRead);wgpuBindGroupRelease(binding);wgpuBindGroupLayoutRelease(layout);wgpuComputePipelineRelease(clear);wgpuShaderModuleRelease(cs);
        }
        wgpuTextureViewRelease(cv);wgpuTextureViewRelease(zv);wgpuTextureRelease(color);wgpuTextureRelease(z);
    }
    check(!d.errors,"clipped PBR fixture GPU validation failed; images cannot qualify");
    unsigned pixels=0,channels=0,nonblack=0,depthUlp=0,depthCoverage=0;
    for(unsigned y=0;y<height;y++)for(unsigned x=0;x<width;x++) {
        pixels+=visibility[(y*width+x)*2]!=UINT32_MAX;
        const auto a=images[0][y*64+x],b=images[1][y*64+x];
        nonblack+=(a&0xffffffu)!=0;
        const auto da=sampledDepth[0][y*width+x],db=sampledDepth[1][y*width+x];
        depthCoverage+=(da<0x3f800000u)!=(db<0x3f800000u);
        if(da<0x3f800000u && db<0x3f800000u)depthUlp=std::max(depthUlp,da>db?da-db:db-da);
        for(unsigned c=0;c<3;c++)channels+=((a>>(c*8))&255)!=((b>>(c*8))&255);
    }
    const auto count=records[81];
    std::cout<<"CLIPPED_PBR case="<<fixture<<" sampler="<<samplerMode<<" uv_scale_index="<<scaleIndex<<" source_triangle=0 polygon_vertices="<<count
             <<" fans="<<(count>=3?count-2:0)<<" compute_owned="<<records[80]<<" compute_pixels="<<pixels
             <<" differing_rgb_channels="<<channels<<" sampled_depth24_max_ulp="<<depthUlp<<" depth_coverage_errors="<<depthCoverage<<'\n';
    if(const char* output=std::getenv("DWARF_VG_CLIPPED_EVIDENCE")) {
        std::filesystem::create_directories(output);
        const auto prefix=std::to_string(fixture)+"-"+std::to_string(samplerMode)+"-"+std::to_string(scaleIndex);
        for(unsigned mode=0;mode<2;mode++) {
            std::ofstream file(std::filesystem::path(output)/(prefix+(mode?"-hybrid.ppm":"-hardware.ppm")),std::ios::binary);
            file<<"P6\n"<<width<<' '<<height<<"\n255\n";
            for(unsigned y=0;y<height;y++)for(unsigned x=0;x<width;x++)for(unsigned c=0;c<3;c++)file.put(char(images[mode][y*64+x]>>(c*8)));
        }
        for(const auto& row:std::array<std::pair<const char*,const std::vector<std::uint32_t>*>,2>{{{"records",&records},{"visibility",&visibility}}}) {
            std::ofstream file(std::filesystem::path(output)/(prefix+"-"+row.first+".bin"),std::ios::binary);
            file.write(reinterpret_cast<const char*>(row.second->data()),row.second->size()*4);
        }
        auto dump=[&](const char* name,const auto& data) {
            std::ofstream file(std::filesystem::path(output)/(prefix+"-"+name+".bin"),std::ios::binary);
            file.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(data[0]));
            check(bool(file),"clipped fixture evidence write failed");
        };
        dump("vertices",vertices);dump("parameters",parameters);dump("material",material);dump("frame",frame);
        dump("hardware-depth24",sampledDepth[0]);dump("hybrid-depth24",sampledDepth[1]);
        if(diagnosticField){dump("hardware-floatbits",images[0]);dump("hybrid-floatbits",images[1]);}
        if(!diagnosticField && samplerMode==0 && (scaleIndex==3 || (fixture==2 && scaleIndex==7))) {
            // Optional bounded GPU witness, not CPU-generated interpolation and
            // not a different production shader. Reuse the exact shared clipped
            // polygon/helper functions; never read a neighbor's visibility ID.
            auto code=source.raster.substr(0,source.raster.find("@compute @workgroup_size(64)\nfn hybrid_raster"));
            const std::string atomic="@group(0) @binding(3) var<storage,read_write> atomicVisibility:array<atomic<vec2u>>;";
            const auto at=code.find(atomic);check(at!=std::string::npos,"clipped witness declaration changed");
            code.replace(at,atomic.size(),"@group(0) @binding(3) var<storage,read> fixtureVisibility:array<vec2u>;");
            code+=R"(
@group(0) @binding(7) var<storage,read_write> witness:array<u32>;
fn fixture_uv(id:u32,weights:vec3f,offset:u32)->vec2f {
 let a=vgReferences[id].x*14u+offset;let b=vgReferences[id+1u].x*14u+offset;let c=vgReferences[id+2u].x*14u+offset;
 let av=vec2f(vgVertices[a],vgVertices[a+1u]);let bv=vec2f(vgVertices[b],vgVertices[b+1u]);let cv=vec2f(vgVertices[c],vgVertices[c+1u]);
 return av+(bv-av)*weights.y+(cv-av)*weights.z;
}
@compute @workgroup_size(64) fn fixture_witness(@builtin(global_invocation_id) gid:vec3u) {
 if(gid.x>=hybrid.dimensions.x*hybrid.dimensions.y){return;}
 let record=fixtureVisibility[gid.x];let at=gid.x*24u;witness[at]=record.x;
 if(record.x==0xffffffffu || record.x==0u){return;}
 let id=(record.x-1u)*3u;let polygon=hybrid_record_polygon(triangleRecords[id/3u]);
 let pixel=vec2u(gid.x%hybrid.dimensions.x,gid.x/hybrid.dimensions.x);
 let sample=hybrid_sample(polygon,vec2i(pixel));let origin=floor(vec2f(pixel)*.5)*2.0+vec2f(.5);
 let left=hybrid_interpolate(polygon,sample.fan,origin);
 let right=hybrid_interpolate(polygon,sample.fan,origin+vec2f(1,0));
 let bottom=hybrid_interpolate(polygon,sample.fan,origin+vec2f(0,1));
 witness[at+1u]=sample.fan;witness[at+2u]=polygon.count;witness[at+3u]=record.y;
 for(var uvSet=0u;uvSet<2u;uvSet++) {
  let uv=fixture_uv(id,sample.weights,6u+uvSet*2u);let l=fixture_uv(id,left.weights,6u+uvSet*2u);
  let r=fixture_uv(id,right.weights,6u+uvSet*2u);let b=fixture_uv(id,bottom.weights,6u+uvSet*2u);
  let offset=at+4u+uvSet*6u;
  witness[offset]=bitcast<u32>(uv.x);witness[offset+1u]=bitcast<u32>(uv.y);
  witness[offset+2u]=bitcast<u32>((r-l).x);witness[offset+3u]=bitcast<u32>((r-l).y);
  witness[offset+4u]=bitcast<u32>((b-l).x);witness[offset+5u]=bitcast<u32>((b-l).y);
 }
 for(var i=0u;i<3u;i++){witness[at+16u+i]=bitcast<u32>(sample.weights[i]);}
 witness[at+19u]=select(0u,1u,left.covered && right.covered && bottom.covered);
}
)";
            auto debugShader=d.shader(code);
            std::array<WGPUBindGroupLayoutEntry,8> entries{};
            for(unsigned i=0;i<8;i++) {
                entries[i].binding=i;entries[i].visibility=WGPUShaderStage_Compute;
                entries[i].buffer.type=i==5?WGPUBufferBindingType_Uniform:
                    (i==6 || i==7)?WGPUBufferBindingType_Storage:WGPUBufferBindingType_ReadOnlyStorage;
            }
            auto dl=makeLayout(entries);WGPUPipelineLayoutDescriptor dp{};dp.bindGroupLayoutCount=1;dp.bindGroupLayouts=&dl;
            auto pl=wgpuDeviceCreatePipelineLayout(d.device,&dp);WGPUComputePipelineDescriptor cp{};
            cp.layout=pl;cp.compute.module=debugShader;cp.compute.entryPoint={"fixture_witness",15};
            auto pipeline=wgpuDeviceCreateComputePipeline(d.device,&cp);
            auto data=d.buffer(width*height*24*4,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);
            std::array<WGPUBindGroupEntry,8> bindings{};
            for(unsigned i=0;i<8;i++){bindings[i].binding=i;bindings[i].buffer=i==7?data:buffers[i];bindings[i].size=wgpuBufferGetSize(bindings[i].buffer);}
            auto dg=group(dl,bindings);auto encoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
            auto pass=wgpuCommandEncoderBeginComputePass(encoder,nullptr);wgpuComputePassEncoderSetPipeline(pass,pipeline);
            wgpuComputePassEncoderSetBindGroup(pass,0,dg,0,nullptr);wgpuComputePassEncoderDispatchWorkgroups(pass,4,1,1);
            wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);d.submit(encoder);
            const auto values=d.read(data);check(!d.errors,"clipped material witness GPU validation");dump("gpu-uv-gradients",values);
            wgpuBufferRelease(data);wgpuBindGroupRelease(dg);wgpuComputePipelineRelease(pipeline);
            wgpuPipelineLayoutRelease(pl);wgpuBindGroupLayoutRelease(dl);wgpuShaderModuleRelease(debugShader);
        }
    }
    if(profile)profileHybridMaterial(d,renderSource,desc,hardware,resolve,clippedResolve,
        std::array<WGPUBindGroup,4>{mg,lg,eg,pg},width,height,vertices.size(),fixture);
    for(auto b:{materialBuffer,frameBuffer,lightBuffer})wgpuBufferRelease(b);
    for(auto g:{mg,lg,eg,pg})wgpuBindGroupRelease(g);
    for(auto l:layouts)wgpuBindGroupLayoutRelease(l);
    wgpuSamplerRelease(sampler);for(auto v:views)wgpuTextureViewRelease(v);for(auto t:textures)wgpuTextureRelease(t);
    wgpuTextureViewRelease(shadowView);wgpuTextureRelease(shadowTexture);
    wgpuRenderPipelineRelease(hardware);wgpuRenderPipelineRelease(resolve);wgpuRenderPipelineRelease(clippedResolve);
    wgpuPipelineLayoutRelease(pipelineLayout);wgpuShaderModuleRelease(shader);
    wgpuComputePipelineRelease(depthPipeline);wgpuShaderModuleRelease(depthShader);
    check(records[80]==1 && (count>3 || (profile && count==3)) && pixels>0,"textured clipped fan did not produce positive compute visibility");
    if(vertices.size()>3) {
        check(records[84+80]==1 && records[84+81]>3,"shared-boundary clipped polygon was not compute-owned");
        bool first=false,second=false;
        for(unsigned i=0;i<visibility.size();i+=2){first=first || visibility[i]==1;second=second || visibility[i]==2;}
        check(first && second,"shared-boundary test needs visible pixels from both source triangles");
    }
    if(!diagnosticField) {
        check(nonblack>0,"clipped PBR hardware reference is empty");
        check(nonblack==pixels,"clipped PBR coverage differs from actual compute visibility");
    }
    // Collect the complete matrix before the caller fails the test. Every RGB,
    // coverage and eight-ULP requirement remains strict; this is not a tolerance
    // increase, expected-failure exit, or suppression of a failed comparison.
    return (!diagnosticField?channels:0)+depthCoverage+(depthUlp>8?1:0);
}
