#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuPageArena.h"
#include "nanite_webgpu/TransformConventions.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
using Scopes=AllocationScope;
bool complete(const std::shared_ptr<GpuAllocationStatus>& s){return s->completed.load(std::memory_order_acquire)==ErrorScopeCount;}
std::uint32_t word(std::span<const std::byte> b,std::size_t at){
    require(at<=b.size() && b.size()-at>=4,"page conversion range");std::uint32_t value=0;
    for(unsigned i=0;i<4;++i)value|=std::uint32_t(std::to_integer<unsigned>(b[at+i]))<<(8*i);return value;
}
}
void GpuPageArena::Owner()const{require(std::this_thread::get_id()==owner,"page arena graphics owner required");}
std::shared_ptr<GpuPageArena> GpuPageArena::Create(WGPUDevice d,WGPUQueue q,
    std::shared_ptr<const cpu::PagedDirectory> directory,std::uint64_t generation,std::uint64_t coarse,std::uint64_t fine,std::shared_ptr<const void> admission,std::shared_ptr<const void> cpuOwner,const math::Mat4& coordinateBasis) {
    ValidateCoordinateBasis(coordinateBasis);
    require(d && q && directory && generation,"page arena registration identity");WGPULimits limits{};
    require(wgpuDeviceGetLimits(d,&limits)==WGPUStatus_Success,"page arena device limits unavailable");
    auto out=std::shared_ptr<GpuPageArena>(new GpuPageArena);out->plan=PlanGpuPageArena(*directory,CaptureGraphicsLimits(limits),coarse,fine);
    out->directory=std::move(directory);out->deviceGeneration=generation;out->device=d;out->queue=q;
    out->admission=std::move(admission);
    out->cpuOwner=std::move(cpuOwner);out->coordinateBasis=coordinateBasis;
    wgpuDeviceAddRef(d);wgpuQueueAddRef(q);
    out->residency=std::make_unique<PageResidency>(out->directory,out->plan.pinnedSlots,out->plan.fineSlots);
    out->failedUploads.resize(out->directory->Pages().size());
    out->uploads.reserve(out->plan.pinnedSlots+out->plan.fineSlots);
    out->allocation=std::make_shared<GpuAllocationStatus>();Scopes scopes(d,out->allocation);
    WGPUBufferDescriptor desc{};desc.size=out->plan.vertexBytes;
    desc.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_Vertex|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc;
    out->vertices=wgpuDeviceCreateBuffer(d,&desc);desc.size=out->plan.indexBytes;
    desc.usage=WGPUBufferUsage_Storage|WGPUBufferUsage_Index|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc;
    out->indices=wgpuDeviceCreateBuffer(d,&desc);require(out->vertices && out->indices,"page arena allocation failure");return out;
}
GpuPageArena::~GpuPageArena(){if(std::this_thread::get_id()!=owner)std::terminate();
    if(vertices)wgpuBufferRelease(vertices);if(indices)wgpuBufferRelease(indices);
    if(queue)wgpuQueueRelease(queue);if(device)wgpuDeviceRelease(device);
}
bool GpuPageArena::Ready()const{Owner();return complete(allocation) && !allocation->failed.load();}
bool GpuPageArena::Failed()const{Owner();return allocation->failed.load();}
bool GpuPageArena::Resident(std::uint32_t id)const{Owner();return residency->Resident(id);}
bool GpuPageArena::UploadFailed(std::uint32_t id)const{Owner();return id<failedUploads.size() && failedUploads[id];}
std::uint32_t GpuPageArena::ResidentPages()const{Owner();return residency->ResidentPages();}
std::uint32_t GpuPageArena::RetiringSlots()const{Owner();return residency->RetiringSlots();}
bool GpuPageArena::Stage(std::shared_ptr<const cpu::DecodedGeometryPage> page){
    Owner();require(page && &page->Directory()==directory.get(),"page upload source revision mismatch");
    const auto id=page->Id();require(id<directory->Pages().size(),"page upload logical ID");
    if(!Ready() || UploadFailed(id) || Resident(id) || std::any_of(uploads.begin(),uploads.end(),[&](const auto& u){return u.lease->page==id;}))return false;
    const auto& e=directory->Pages()[id];require(page->Bytes().size()==e.decodedBytes,"page upload decoded length");
    auto lease=residency->Acquire(id);if(!lease)return false;
    const auto slotId=lease->slot;
    const auto firstVertex=slotId*plan.verticesPerSlot,firstIndex=slotId*plan.indicesPerSlot;
    auto node=math::Mat4::identity();const auto& source=directory->Source().Artifact();
    std::copy(source.source.nodeTransform.begin(),source.source.nodeTransform.end(),node.m);ConservativeTransformScale(node);
    const auto& cluster=source.geometry->clusters[id];const auto raw=std::span(page->Bytes());
    std::vector<HardwareVertex> converted(e.vertices);std::vector<std::uint32_t> relocated(e.indices);
    // DecodedGeometryPage is factory-owned semantic evidence, not arbitrary bytes.
    // Recheck logical references here and use the common production bake exactly once.
    const HardwareVertexBaker baker(node,coordinateBasis);
    for(unsigned v=0;v<e.vertices;++v){const auto original=word(raw,v*cpu::PageVertexStride);
        require(original==cluster.vertices[v] && original<source.geometry->fallback.vertices.size(),"page upload vertex identity");
        converted[v]=baker.Bake(source.geometry->fallback.vertices[original]);
    }
    for(unsigned i=0;i<e.indices;++i){const auto local=word(raw,std::size_t(e.vertices)*cpu::PageVertexStride+i*4);
        require(local<e.vertices,"page upload local index");relocated[i]=firstVertex+local;
    }
    auto status=std::make_shared<GpuAllocationStatus>();
    // All allocations/conversion precede the first queue write. Pending leases
    // protect the slot until owner adoption; WebGPU orders writes before draws.
    uploads.push_back({lease,std::move(page),status});
    Scopes scopes(device,status);
    if(rejectNextUpload){
        rejectNextUpload=false;
        // Deliberate scoped validation failure: no buffer contents are changed.
        // This exercises real asynchronous upload rejection without exhausting
        // system memory or weakening ordinary validation/error reporting.
        const std::uint32_t rejected=0;wgpuQueueWriteBuffer(queue,vertices,1,&rejected,sizeof(rejected));return true;
    }
    wgpuQueueWriteBuffer(queue,vertices,std::uint64_t(firstVertex)*sizeof(HardwareVertex),converted.data(),converted.size()*sizeof(HardwareVertex));
    wgpuQueueWriteBuffer(queue,indices,std::uint64_t(firstIndex)*4,relocated.data(),relocated.size()*4);return true;
}
void GpuPageArena::Pump(){Owner();for(auto u=uploads.begin();u!=uploads.end();){
    if(!complete(u->status)){++u;continue;}
    if(!u->status->failed.load())residency->Publish(u->lease);
    else failedUploads[u->lease->page]=1;
    u=uploads.erase(u);
}}
bool GpuPageArena::Evict(std::uint32_t id){Owner();return residency->Evict(id);}
std::shared_ptr<const HardwareGeometry> GpuPageArena::Snapshot(){
    Owner();require(Ready(),"page snapshot arena not ready");Pump();
    require(snapshotGeneration<UINT64_MAX,"page snapshot generation exhausted");
    struct SnapshotLease {std::shared_ptr<GpuPageArena> arena;std::vector<std::shared_ptr<const Lease>> pages;};
    auto lease=std::make_shared<SnapshotLease>();lease->arena=shared_from_this();lease->pages=residency->Capture();
    auto out=std::shared_ptr<HardwareGeometry>(new HardwareGeometry);out->cpuOwner=lease;
    out->vertices=vertices;out->indices=indices;wgpuBufferAddRef(vertices);wgpuBufferAddRef(indices);
    out->bytes=plan.totalBytes;out->deviceGeneration=deviceGeneration;out->residencyGeneration=++snapshotGeneration;
    out->pageDirectoryIdentity=directory->Identity();
    out->pagedDirectory=directory;
    out->arenaAdmission=admission;
    const auto& source=directory->Source().Artifact();out->hierarchy=source.geometry;out->identity=source.key;
    auto node=math::Mat4::identity();std::copy(source.source.nodeTransform.begin(),source.source.nodeTransform.end(),node.m);
    out->sourceToRender=coordinateBasis*node;
    out->ranges.resize(directory->Pages().size());out->pageMappings.resize(directory->Pages().size());
    for(const auto& e:directory->Pages()){
        auto& r=out->ranges[e.id];r={UINT32_MAX,e.indices,e.primitive,source.geometry->bundles[e.bundle].level};
        auto& m=out->pageMappings[e.id];m.logical=e.id;m.indexCount=e.indices;
        if(const auto& p=lease->pages[e.id]){
            m.slot=p->slot;m.generation=p->generation;m.expectedGeneration=residency->Generation(p->slot);
            m.firstVertex=p->slot*plan.verticesPerSlot;m.vertexCount=e.vertices;
            m.firstIndex=r.firstIndex=p->slot*plan.indicesPerSlot;
        }
    }return out;
}
}
