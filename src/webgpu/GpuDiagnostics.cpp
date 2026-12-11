#include "nanite_webgpu/webgpu/GpuDiagnostics.h"
#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/GeometryPages.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
}
std::shared_ptr<GpuDiagnosticReadback> GpuDiagnosticReadback::Create(WGPUDevice device) {
    auto result=std::shared_ptr<GpuDiagnosticReadback>(new GpuDiagnosticReadback);
    AllocationScope scopes(device,result->allocation);
    WGPUBufferDescriptor descriptor{};descriptor.size=StorageBytes;descriptor.usage=WGPUBufferUsage_CopyDst|WGPUBufferUsage_MapRead;
    result->staging=wgpuDeviceCreateBuffer(device,&descriptor);
    require(result->staging,"GPU diagnostic allocation failed");return result;
}
void GpuDiagnosticReadback::Encode(WGPUCommandEncoder encoder,
    const GpuDrivenFrame& frame,std::vector<GpuDiagnosticIdentity> identities,const SelectionView& view,
    const SelectionPolicy& policy,bool disableFrustum,std::uint64_t epoch,std::uint64_t serial) {
    require(std::this_thread::get_id()==owner && AllocationReady() && !captured.serial,"GPU diagnostic allocation/encoding state");
    require(identities.size()==frame.plan.instances,"GPU diagnostic identity count");
    const auto bytes=frame.plan.selectionBytes+frame.plan.indirectBytes+frame.plan.mappingBytes;
    require(bytes<=StorageBytes,"GPU diagnostic per-request staging budget");
    require(frame.geometry->packing.bundles.size()*std::uint64_t(identities.size())<=262144,
        "GPU diagnostic oracle work budget");
    auto estimate=frame.plan.mappingBytes+frame.plan.indirectBytes+identities.size()*(sizeof(GpuDiagnosticInstance)+
        frame.geometry->packing.capacity.bundles*16+frame.geometry->packing.capacity.clusters*4);
    for(const auto& i:identities)estimate+=i.source.size()+i.materials.size()*8;
    require(estimate<=4ull<<20,"GPU diagnostic CPU snapshot budget");
    geometry=frame.geometry;plan=frame.plan;
    selectionBytes=frame.plan.selectionBytes;argumentBytes=frame.plan.indirectBytes;
    auto& c=captured;c.epoch=epoch;c.serial=serial;c.bytes=bytes;
    c.deviceGeneration=frame.geometry->source->deviceGeneration;c.geometryIdentity=frame.geometry->source->identity;
    c.pageDirectoryIdentity=frame.geometry->source->pageDirectoryIdentity;c.residencyGeneration=frame.geometry->source->residencyGeneration;
    c.view=view;c.policy=policy;c.frustumDisabled=disableFrustum;
    for(auto& identity:identities){GpuDiagnosticInstance i;i.identity=std::move(identity);c.instances.push_back(std::move(i));}
    wgpuCommandEncoderCopyBufferToBuffer(encoder,frame.selected,0,staging,0,frame.plan.selectionBytes);
    wgpuCommandEncoderCopyBufferToBuffer(encoder,frame.arguments,0,staging,frame.plan.selectionBytes,frame.plan.indirectBytes);
    wgpuCommandEncoderCopyBufferToBuffer(encoder,frame.mappings,0,staging,
        frame.plan.selectionBytes+frame.plan.indirectBytes,frame.plan.mappingBytes);
}
GpuDiagnosticReadback::~GpuDiagnosticReadback(){if(std::this_thread::get_id()!=owner)std::terminate();if(staging)wgpuBufferRelease(staging);}
void GpuDiagnosticReadback::RefreshRasterResult(WGPUCommandEncoder encoder,const GpuDrivenFrame& frame,WGPUBuffer mask) {
    require(std::this_thread::get_id()==owner && !submitted,"GPU raster diagnostic owner/state");
    if(geometry!=frame.geometry || plan.instances!=frame.plan.instances || plan.batches!=frame.plan.batches)return;
    require(frame.instanceIds.size()==plan.instances,"GPU raster diagnostic entity count");
    for(unsigned n=0;n<plan.instances;++n)if(captured.instances[n].identity.instance!=frame.instanceIds[n])return;
    wgpuCommandEncoderCopyBufferToBuffer(encoder,frame.arguments,0,staging,selectionBytes,argumentBytes);
    wgpuCommandEncoderCopyBufferToBuffer(encoder,frame.mappings,0,staging,selectionBytes+argumentBytes,plan.mappingBytes);
    const auto base=selectionBytes+argumentBytes+plan.mappingBytes;
    captured.occlusionApplied=mask!=nullptr;
    // The existing bounded staging admission still applies to the extension.
    if(mask && plan.selectionBytes<=StorageBytes-base) {
        maskBytes=plan.selectionBytes;wgpuCommandEncoderCopyBufferToBuffer(encoder,mask,0,staging,base,maskBytes);
        captured.bytes=base+maskBytes;captured.occlusionCountersAvailable=true;
    }
}
void GpuDiagnosticReadback::Submitted() {
    require(std::this_thread::get_id()==owner && !submitted,"GPU diagnostic submission owner/state");submitted=true;
    auto* lease=new std::shared_ptr<State>(state);WGPUBufferMapCallbackInfo callback{};
    callback.mode=WGPUCallbackMode_AllowProcessEvents;callback.userdata1=lease;
    callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
        auto* flag=static_cast<std::shared_ptr<State>*>(data);
        (*flag)->success.store(status==WGPUMapAsyncStatus_Success);
        (*flag)->done.store(true,std::memory_order_release);delete flag;
    };
    wgpuBufferMapAsync(staging,WGPUMapMode_Read,0,captured.bytes,callback);
}
bool GpuDiagnosticReadback::Ready() const {return submitted && state->done.load(std::memory_order_acquire);}
GpuDiagnosticResult GpuDiagnosticReadback::Resolve() {
    require(std::this_thread::get_id()==owner && Ready() && !resolved,"GPU diagnostic resolution owner/state");resolved=true;
    if(!state->success.load()){captured.error="GpuDiagnosticMapFailed";return std::move(captured);}
    // All data is copied before unmapping; exception paths unmap as well.
    std::vector<std::uint32_t> words(captured.bytes/4);
    const auto* mapped=wgpuBufferGetConstMappedRange(staging,0,captured.bytes);
    if(!mapped){captured.error="GpuDiagnosticNullMap";wgpuBufferUnmap(staging);return std::move(captured);}
    std::memcpy(words.data(),mapped,captured.bytes);wgpuBufferUnmap(staging);
    try {
        const auto& h=*geometry->source->hierarchy;const auto& packing=geometry->packing;
        const auto args=selectionBytes/4,maps=args+argumentBytes/4;
        captured.arguments.assign(words.begin()+args,words.begin()+maps);
        captured.mappings.assign(words.begin()+maps,words.begin()+maps+plan.mappingBytes/4);
        const auto maskStart=maps+plan.mappingBytes/4;
        for(unsigned b=0;b<plan.batches;b++) {
            const auto at=b*4;const auto count=captured.arguments[at];
            require(count<=plan.reservations[b].capacity && count%3==0 && captured.arguments[at+1]==1 &&
                captured.arguments[at+2]==plan.reservations[b].firstVertex && captured.arguments[at+3]==0,
                "GPU diagnostic indirect invariant");
            require(captured.mappings[(plan.instances*plan.primitives+b)*4+2]==0,"GPU diagnostic batch fault");
            captured.triangles+=count/3;captured.activeBatches+=count!=0;
        }
        std::vector<unsigned> parent(h.bundles.size(),UINT32_MAX);
        for(unsigned b=0;b<h.bundles.size();b++)for(auto child:h.bundles[b].children)parent[child]=b;
        for(unsigned n=0;n<plan.instances;n++) {
            auto& i=captured.instances[n];const auto at=n*plan.selectionStride;const auto count=words[at];
            require(!words[at+3] && count && count<=packing.capacity.bundles,"GPU diagnostic cut fault");
            i.visited=words[at+1];i.culled=words[at+2];captured.visited+=i.visited;
            if(plan.requestCapacity){
                const auto requests=at+4+packing.capacity.bundles*2;
                require(words[requests]<=plan.requestCapacity && words[requests+1]<=1 && words[requests+2]<=packing.capacity.bundles,
                    "GPU residency diagnostic counter invariant");
                i.residencyLimitedBundles=words[requests+2];i.residencyLimited=i.residencyLimitedBundles!=0;
            }
            if(maskBytes){require(words[maskStart+at]<=count && words[maskStart+at+1]<=words[maskStart+at] && words[maskStart+at+2]<=1,
                    "GPU occlusion diagnostic counter invariant");
                captured.occlusionTestedBundles+=words[maskStart+at];
                captured.occlusionRejectedBundles+=words[maskStart+at+1];
                require(words[maskStart+at+3]%3==0,"GPU occluder prepass triangle invariant");
                captured.occluderPrepassTriangles+=words[maskStart+at+3]/3;
                i.occlusionRejected=words[maskStart+at+2]!=0;captured.occlusionRejectedInstances+=i.occlusionRejected;}
            for(unsigned k=0;k<count;k++) {
                const auto node=words[at+4+k*2];require(node<packing.bundles.size(),"GPU diagnostic bundle reference");
                const auto id=packing.bundles[node].links[3];i.bundles.push_back(id);
                if(maskBytes){require(words[maskStart+at+4+k*2]<=1,"GPU occlusion diagnostic mask invariant");
                    if(words[maskStart+at+4+k*2])i.occludedBundles.push_back(id);
                    const auto reason=words[maskStart+at+5+k*2];require(reason<=5,"GPU occlusion reason invariant");
                    i.bundleVisibilityReasons.push_back(reason);captured.occlusionUncertainBundles+=reason==2 || reason==3;
                    captured.occlusionIncompleteCoverageBundles+=reason==4;}
                const auto error=std::bit_cast<float>(words[at+5+k*2]);
                require(std::isfinite(error) && error>=0,"GPU diagnostic nonfinite/negative projected error");
                if(captured.policy.mode==DetailMode::Automatic && error>captured.policy.pixelError){
                    require(bool(geometry->source->pagedDirectory),"GPU diagnostic target violation");
                    i.residencyLimited=true; // Verified against the resident-cut oracle below.
                }
                i.projectedErrors.push_back(error);captured.maximumProjectedError=std::max(captured.maximumProjectedError,double(error));
                i.clusters.insert(i.clusters.end(),h.bundles[id].clusters.begin(),h.bundles[id].clusters.end());
            }
            cpu::ValidateCut(h,i.bundles);
            if(geometry->source->pagedDirectory)for(auto cluster:i.clusters){
                require(cluster<geometry->source->pageMappings.size(),"GPU selected page outside mapping");
                const auto& page=geometry->source->pageMappings[cluster];
                require(page.slot!=UINT32_MAX && page.generation && page.generation==page.expectedGeneration,"GPU selected nonresident/stale page");
            }
            // Culled subtrees retain a complete cut but may deliberately be coarse.
            // Only unculled cuts can be compared wholesale to the no-culling oracle.
            if(!i.culled) {
                const auto reference=Select(h,i.identity.world*geometry->source->sourceToRender,captured.view,captured.policy);
                require(bool(reference),"GPU diagnostic CPU oracle rejected captured state");i.oracleChecked=true;
                auto referenceBundles=reference.bundles;
                if(geometry->source->pagedDirectory){std::vector<std::uint8_t> resident(geometry->source->pageMappings.size());
                    for(unsigned p=0;p<resident.size();++p)resident[p]=geometry->source->pageMappings[p].slot!=UINT32_MAX;
                    referenceBundles=cpu::ReferenceResidentCut(*geometry->source->pagedDirectory,referenceBundles,resident).bundles;
                }
                i.oracleEqual=i.bundles==referenceBundles;i.conservativeRefinement=true;
                for(auto b:i.bundles) {
                    bool found=false;
                    for(auto p=b;p!=UINT32_MAX;p=parent[p])if(std::find(referenceBundles.begin(),referenceBundles.end(),p)!=referenceBundles.end()){found=true;break;}
                    if(!found)i.conservativeRefinement=false;
                }
                require(i.conservativeRefinement,"GPU diagnostic unsafe coarser cut");
            }
        }
    }catch(const std::exception& e){captured.error=e.what();}
    return std::move(captured);
}
}
