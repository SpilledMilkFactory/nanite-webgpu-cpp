#include "GpuContext.h"
#include "Material.h"
#include "nanite_webgpu/webgpu/GpuDiagnostics.h"
#include "nanite_webgpu/MemoryBudget.h"
#include "nanite_webgpu/PageStreaming.h"
#include "nanite_webgpu/webgpu/Completion.h"
#include "nanite_webgpu/webgpu/GpuFramePool.h"
#include "nanite_webgpu/webgpu/GpuRasterPipelines.h"
#include "nanite_webgpu/webgpu/GpuPageArena.h"
#include "nanite_webgpu/webgpu/GpuPageRequests.h"
#include "nanite_webgpu/webgpu/GpuOcclusion.h"
#include "nanite_webgpu/webgpu/Limits.h"
#include "nanite_webgpu/DecodedGeometryPage.h"
#include <set>
#include <fstream>
namespace n=nanite_webgpu;
#ifdef NANITE_WEBGPU_WGPU
inline constexpr auto SceneDepth=WGPUTextureFormat_Depth32Float;
#else
inline constexpr auto SceneDepth=WGPUTextureFormat_Depth24Plus;
#endif
n::Mesh grid(unsigned count=16) {
 n::Mesh mesh;for(unsigned y=0;y<=count;++y)for(unsigned x=0;x<=count;++x){n::Vertex v;
 v.position={float(x)/count*2-1,float(y)/count*2-1,0};v.normal={0,0,1};v.uv={float(x)/count,float(y)/count};v.uv1=v.uv;v.tangent={1,0,0,1};mesh.vertices.push_back(v);}
 for(unsigned y=0;y<count;++y)for(unsigned x=0;x<count;++x){auto a=y*(count+1)+x;mesh.indices.insert(mesh.indices.end(),{a,a+1,a+count+2,a,a+count+2,a+count+1});}
 mesh.primitives.push_back({0,std::uint32_t(mesh.indices.size()),-1});return mesh;
}
struct Rendering {
 Gpu& g;n::MemoryBudget hybridBudget{64ull<<20};n::GpuFramePool pool;std::shared_ptr<n::GpuDrivenGeometry> cached;
 WGPUBindGroupLayout cameraLayout=nullptr,empty=nullptr;WGPUBindGroup cameraGroup=nullptr;
 WGPUTexture color=nullptr,depth=nullptr;WGPUTextureView colorView=nullptr,depthView=nullptr;
 std::shared_ptr<n::GpuRasterPipelines> raster;std::shared_ptr<n::GpuHybrid> hybrid;
 std::vector<std::uint32_t> lastRequests;unsigned lastBundleCount=0;
 n::SelectionView view; n::SelectionPolicy policy;
 Rendering(Gpu& gpu,bool useHybrid):g(gpu),pool(gpu.device){
 view.width=view.height=64;view.view.m[14]=-3;view.projection=n::math::Mat4::orthographic_center_rh_zo(1.5,1.5,.05,100);policy.mode=n::DetailMode::Finest;
 WGPUBindGroupLayoutEntry binding{};binding.visibility=WGPUShaderStage_Vertex|WGPUShaderStage_Fragment;binding.buffer.type=WGPUBufferBindingType_Uniform;
 WGPUBindGroupLayoutDescriptor ld{};ld.entryCount=1;ld.entries=&binding;cameraLayout=wgpuDeviceCreateBindGroupLayout(g.device,&ld);ld.entryCount=0;empty=wgpuDeviceCreateBindGroupLayout(g.device,&ld);
 auto camera=g.buffer(64,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst);auto vp=view.projection*view.view;wgpuQueueWriteBuffer(g.queue,camera,0,vp.m,64);
 WGPUBindGroupEntry entry{};entry.binding=0;entry.buffer=camera;entry.size=64;WGPUBindGroupDescriptor bd{};bd.layout=cameraLayout;bd.entryCount=1;bd.entries=&entry;cameraGroup=wgpuDeviceCreateBindGroup(g.device,&bd);
 raster=n::GpuRasterPipelines::Create(g.device,cameraLayout,empty,WGPUTextureFormat_RGBA8Unorm,SceneDepth,DemoMaterial);
 g.until([&]{return raster->Ready()||raster->Failed();});require(raster->Ready(),"raster allocation rejected");
 if(useHybrid){
#ifdef NANITE_WEBGPU_WGPU
 bool rejected=false;try{n::GpuHybrid::Create(g.device,cameraLayout,empty,WGPUTextureFormat_RGBA8Unorm,WGPUTextureFormat_Depth24Plus,DemoMaterial);}catch(const std::runtime_error&){rejected=true;}require(rejected,"unqualified depth profile admitted");
#endif
 hybrid=n::GpuHybrid::Create(g.device,cameraLayout,empty,WGPUTextureFormat_RGBA8Unorm,SceneDepth,DemoMaterial);g.until([&]{return hybrid->Ready()||hybrid->Failed();});require(hybrid->Ready(),"hybrid program rejected");}
 WGPUTextureDescriptor td=WGPU_TEXTURE_DESCRIPTOR_INIT;td.dimension=WGPUTextureDimension_2D;td.size={64,64,1};td.mipLevelCount=td.sampleCount=1;td.format=WGPUTextureFormat_RGBA8Unorm;td.usage=WGPUTextureUsage_RenderAttachment|WGPUTextureUsage_CopySrc;color=wgpuDeviceCreateTexture(g.device,&td);colorView=wgpuTextureCreateView(color,nullptr);
 td.format=SceneDepth;td.usage=WGPUTextureUsage_RenderAttachment;depth=wgpuDeviceCreateTexture(g.device,&td);depthView=wgpuTextureCreateView(depth,nullptr);
 }
 void ReleaseIdle(){cached.reset();pool.TrimCompleted();}
 ~Rendering(){ReleaseIdle();hybrid.reset();raster.reset();wgpuTextureViewRelease(colorView);wgpuTextureViewRelease(depthView);wgpuTextureRelease(color);wgpuTextureRelease(depth);wgpuBindGroupRelease(cameraGroup);wgpuBindGroupLayoutRelease(cameraLayout);wgpuBindGroupLayoutRelease(empty);}
 std::vector<std::uint32_t> render(std::shared_ptr<const n::HardwareGeometry> source,bool useHybrid=false,bool useOcclusion=false){
 auto geometry=cached&&cached->source==source?cached:n::GpuDrivenGeometry::Create(g.device,g.queue,source);cached=geometry;g.until([&]{return geometry->AllocationReady()||geometry->AllocationFailed();});require(geometry->AllocationReady(),"selection allocation rejected");
 WGPULimits limits{};require(wgpuDeviceGetLimits(g.device,&limits)==WGPUStatus_Success,"limits");const std::array<std::uint32_t,1> mapping{0};
 auto plan=n::PlanGpuFrame(geometry->packing,1,mapping,1,n::CaptureGraphicsLimits(limits),64ull<<20,source->pagedDirectory?64:0);
 auto frame=pool.Acquire(plan,geometry);g.until([&]{return frame->AllocationReady()||frame->AllocationFailed();});require(frame->AllocationReady(),"frame allocation rejected");
 std::shared_ptr<n::GpuPageRequests> requests;
 if(source->pagedDirectory){requests=n::GpuPageRequests::Create(g.device,plan);g.until([&]{return requests->AllocationReady()||requests->AllocationFailed();});require(requests->AllocationReady(),"page readback allocation");}
 std::shared_ptr<n::HybridFrame> h;std::shared_ptr<n::OcclusionFrame> o;
 if(useHybrid){h=frame->hybrid&&frame->hybrid->Matches(*frame,64,64)?frame->hybrid:n::HybridFrame::Create(g.device,hybrid,frame,64,64,hybridBudget.TryReserve(n::HybridFrame::RequiredBytes(plan,64,64,hybrid->compactEnabled)));g.until([&]{return h->Ready()||h->Failed();});require(h->Ready(),"hybrid frame");}
 if(useOcclusion){auto program=n::GpuOcclusion::Create(g.device,geometry->computeLayout);g.until([&]{return program->Ready()||program->Failed();});require(program->Ready(),"occlusion program");const std::array frames{frame};o=n::OcclusionFrame::Create(g.device,program,frames,n::PlanOcclusion(64,64,limits.maxTextureDimension2D,64ull<<20));g.until([&]{return o->Ready()||o->Failed();});require(o->Ready(),"occlusion frame");}
 auto diagnostic=n::GpuDiagnosticReadback::Create(g.device);g.until([&]{return diagnostic->AllocationReady()||diagnostic->AllocationFailed();});require(diagnostic->AllocationReady(),"diagnostic allocation");frame->instanceIds={1};
 auto e=wgpuDeviceCreateCommandEncoder(g.device,nullptr);auto packed=n::PackGpuInstance(n::math::Mat4::identity(),source->sourceToRender,view,policy);frame->Encode(g.queue,e,std::span(&packed,1),mapping);
 if(requests)requests->Encode(e,frame,{1,1,source->deviceGeneration,1,source->residencyGeneration,source->pageDirectoryIdentity});
 n::GpuDiagnosticIdentity identity;identity.instance=1;identity.instanceGeneration=1;identity.sourceGeneration=1;identity.domain=1;identity.source="procedural-demo";identity.materials={1};diagnostic->Encode(e,*frame,{identity},view,policy,false,1,1);
 const auto vp=view.projection*view.view;
 if(h){const n::HybridBatch batch{false,true};h->Encode(g.queue,e,vp,std::span(&batch,1));}
 if(o){const n::OcclusionDraw draw{frame,0,true,false};o->Encode(g.queue,e,vp,std::span(&draw,1));}
 WGPURenderPassColorAttachment c=WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;c.view=colorView;c.loadOp=WGPULoadOp_Clear;c.storeOp=WGPUStoreOp_Store;
 WGPURenderPassDepthStencilAttachment z=WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;z.view=depthView;z.depthLoadOp=WGPULoadOp_Clear;z.depthStoreOp=WGPUStoreOp_Store;z.depthClearValue=1;
 WGPURenderPassDescriptor rd{};rd.colorAttachmentCount=1;rd.colorAttachments=&c;rd.depthStencilAttachment=&z;
 frame->hybrid=h;frame->occlusion=o;const std::array<std::shared_ptr<const void>,1> extra{diagnostic};pool.PrepareSubmission(frame,1,extra);
 auto pass=wgpuCommandEncoderBeginRenderPass(e,&rd);wgpuRenderPassEncoderSetBindGroup(pass,0,cameraGroup,0,nullptr);
 if(h)h->Draw(pass,0,true,false);else {wgpuRenderPassEncoderSetPipeline(pass,raster->Get(true,false));wgpuRenderPassEncoderSetBindGroup(pass,3,frame->pullingBindings,0,nullptr);wgpuRenderPassEncoderDrawIndirect(pass,frame->arguments,0);}
 wgpuRenderPassEncoderEnd(pass);wgpuRenderPassEncoderRelease(pass);g.submit(e);pool.Submitted(g.queue,frame);diagnostic->Submitted();if(requests)requests->Submitted();
 g.until([&]{return diagnostic->Ready();});auto observed=diagnostic->Resolve();require(observed.error.empty()&&!observed.instances.empty()&&observed.instances[0].oracleChecked,"GPU diagnostic oracle not checked");
 lastRequests.clear();if(requests){g.until([&]{return requests->Ready();});auto result=requests->Resolve();require(!result.failed,"page request resolution");lastRequests=std::move(result.pages);}
 lastBundleCount=g.read(frame->selected,plan.selectionBytes)[0];
 const auto args=g.read(frame->arguments,16);require(args[0]>0 && args[0]%3==0 && args[1]==1,"no actual GPU indirect triangles");
 if(h){auto words=g.read(h->VisibilityForTesting(),64*64*8);unsigned pixels=0;for(unsigned i=0;i<words.size();i+=2)pixels+=words[i]!=UINT32_MAX;require(pixels>0,"hybrid exercised zero compute-owned pixels");std::cout<<"HYBRID positive_pixels="<<pixels<<'\n';}
 auto output=g.buffer(64*64*4,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst);auto copy=wgpuDeviceCreateCommandEncoder(g.device,nullptr);WGPUTexelCopyTextureInfo from{};from.texture=color;WGPUTexelCopyBufferInfo to{};to.buffer=output;to.layout.bytesPerRow=256;to.layout.rowsPerImage=64;WGPUExtent3D size{64,64,1};wgpuCommandEncoderCopyTextureToBuffer(copy,&from,&to,&size);g.submit(copy);
 auto pixels=g.map(output,64*64*4);g.until([&]{pool.Pump();return !pool.Pending();});unsigned positive=0;for(auto pixel:pixels)positive+=(pixel&0xffffffu)!=0;require(positive>100,"indirect draw produced no material pixels");std::cout<<"DRAW vertices="<<args[0]<<" positive_pixels="<<positive<<" transient_bytes="<<plan.totalBytes<<" hierarchy_bytes="<<geometry->bytes<<'\n';return pixels;
 }
};
int main(int argc,char** argv)try{
 require(argc>=2,"runtime demo: hardware|hybrid|occlusion|pages");std::string mode=argv[1];require(mode=="hardware"||mode=="hybrid"||mode=="occlusion"||mode=="pages","unknown demo mode");Gpu g;g.init(mode=="hybrid");Rendering render(g,mode=="hybrid");
 std::vector<std::byte> raw,archive;
#ifdef NANITE_RUNTIME_DEMO_COOK
 auto cooked=n::cpu::CookMesh(n::MeshView(grid()));require(bool(cooked),cooked.error.c_str());n::cpu::SourceInfo info;raw=n::cpu::SerializeArtifact(info,*cooked.hierarchy);
 auto source=n::cpu::ReadPagedSource(raw);if(mode=="pages")archive=n::cpu::SerializePagedGeometry(*source);
#else
 require(argc==4,"installed consumer requires mode artifact.vgc pages.vgpages");
 auto read=[](const char* path){std::ifstream f(path,std::ios::binary|std::ios::ate);require(bool(f),"fixture open");const auto size=f.tellg();require(size>0&&size<=(64ll<<20),"fixture byte limit");std::vector<std::byte> data{std::size_t(size)};f.seekg(0);f.read(reinterpret_cast<char*>(data.data()),data.size());require(bool(f),"fixture read");return data;};
 raw=read(argv[2]);if(mode=="pages")archive=read(argv[3]);auto source=n::cpu::ReadPagedSource(raw);
#endif
 if(mode!="pages"){
 auto hardware=n::HardwareGeometry::Upload(g.instance,g.device,g.queue,source->Artifact(),64ull<<20,1);
 auto baseline=render.render(hardware);auto repeated=render.render(hardware);require(repeated==baseline,"pooled generation changed output");if(mode!="hardware"){auto actual=render.render(hardware,mode=="hybrid",mode=="occlusion");require(actual==baseline,"optional path material pixels differ");}
 }else {
 auto directory=n::cpu::ReadPagedDirectory(std::span(archive).first(n::cpu::PagedHeaderBytes+source->Artifact().geometry->clusters.size()*n::cpu::PageDirectoryEntryBytes),archive.size(),source);
 auto arena=n::GpuPageArena::Create(g.device,g.queue,directory,1,16ull<<20,16ull<<20);g.until([&]{return arena->Ready()||arena->Failed();});require(arena->Ready(),"arena rejected");
 n::PageStreaming stream(directory,1);n::PageUploadOperations ops;
 ops.ready=[&]{return arena->Ready();};ops.resident=[&](unsigned id){return arena->Resident(id);};ops.failed=[&](unsigned id){return arena->UploadFailed(id);};ops.evict=[&](unsigned id){return arena->Evict(id);};ops.stage=[&](auto page){return arena->Stage(std::move(page));};
 auto pump=[&]{arena->Pump();const auto used=stream.Pump(ops,2);for(auto request:stream.TakeReads(2)){const auto& p=directory->Pages()[request.page];auto page=n::cpu::DecodedGeometryPage::Decode(directory,p.id,std::span(archive).subspan(p.offset,p.compressedBytes));require(stream.CompleteRead(request,std::move(page)),"current source result rejected");}stream.Pump(ops,2-used);};
 stream.Roots();g.until([&]{pump();return stream.CoarseReady(ops)||stream.Failed();});require(stream.CoarseReady(ops),"coarse publication failed");
 auto coarse=arena->Snapshot();render.render(coarse);const auto coarseCount=render.lastBundleCount;unsigned iterations=0;
 require(!render.lastRequests.empty(),"GPU generated no fine demand");
 while(!render.lastRequests.empty()&&iterations++<100){stream.Demand(render.lastRequests);pump();render.render(arena->Snapshot());}
 require(render.lastRequests.empty()&&render.lastBundleCount>coarseCount,"GPU demand did not produce fine coverage");const auto stats=stream.Statistics();require(stats.uploaded>0,"no streamed uploads");
 // Fine-slot reuse remains blocked by an old mapping even after eviction.
 WGPULimits limits{};wgpuDeviceGetLimits(g.device,&limits);auto base=n::PlanGpuPageArena(*directory,n::CaptureGraphicsLimits(limits),16ull<<20,0);auto slotBytes=base.pinnedCapacity/base.pinnedSlots;
 auto tight=n::GpuPageArena::Create(g.device,g.queue,directory,1,base.pinnedCapacity,slotBytes);g.until([&]{return tight->Ready()||tight->Failed();});require(tight->Ready(),"tight arena allocation");
 std::vector<unsigned> fine;for(const auto& p:directory->Pages())if(!p.Pinned())fine.push_back(p.id);require(fine.size()>1,"pressure fixture needs two fine pages");
 auto decode=[&](unsigned id){const auto& p=directory->Pages()[id];return n::cpu::DecodedGeometryPage::Decode(directory,id,std::span(archive).subspan(p.offset,p.compressedBytes));};
 for(const auto& p:directory->Pages())if(p.Pinned()){require(tight->Stage(decode(p.id)),"tight root stage");g.until([&]{tight->Pump();return tight->Resident(p.id)||tight->UploadFailed(p.id);});}
 require(tight->Stage(decode(fine[0])),"first fine stage");g.until([&]{tight->Pump();return tight->Resident(fine[0])||tight->UploadFailed(fine[0]);});auto old=tight->Snapshot();require(tight->Evict(fine[0]),"fine eviction");require(!tight->Stage(decode(fine[1]))&&tight->RetiringSlots()==1,"old mapping overwritten");render.render(old);render.ReleaseIdle();old.reset();require(tight->Stage(decode(fine[1])),"completed old mapping did not release slot");g.until([&]{tight->Pump();return tight->Resident(fine[1])||tight->UploadFailed(fine[1]);});render.render(tight->Snapshot());
 for(const auto& p:directory->Pages())if(p.Pinned())require(!tight->Evict(p.id),"coarse root evicted");stream.Cancel();
 std::cout<<"PAGES streamed="<<stats.uploaded<<" coarse_bundles="<<coarseCount<<" fine_bundles="<<render.lastBundleCount<<" pressure_slots=1 old_snapshot_reuse_blocked=true arena_bytes="<<arena->Plan().totalBytes<<'\n';

 }
 require(g.errors==0,"unexpected native validation errors");std::cout<<"PASS standalone "<<mode<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
