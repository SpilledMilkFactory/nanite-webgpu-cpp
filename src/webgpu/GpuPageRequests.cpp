#include "nanite_webgpu/webgpu/AllocationScope.h"
#include "nanite_webgpu/webgpu/Backend.h"
#include "nanite_webgpu/webgpu/GpuPageRequests.h"
#include <algorithm>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
namespace nanite_webgpu {
namespace {void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}}
namespace {
void traceReadback(const char* event,const GpuPageRequestIdentity& id,std::uint64_t bytes){
    static const bool enabled=[] {const char* p=std::getenv("NANITE_WEBGPU_STREAMING_TRACE");return p && std::string_view(p)=="1";}();
    if(!enabled)return;
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::clog<<"VG_PAGE_EVENT {\"event\":\""<<event<<"\",\"directory\":\""<<cpu::Hex(id.directory)<<"\",\"project\":"<<id.project
        <<",\"source_generation\":"<<id.source<<",\"device\":"<<id.device<<",\"frame\":"<<id.frame<<",\"mapping\":"<<id.mapping
        <<",\"bytes\":"<<bytes<<",\"monotonic_ns\":"<<ns<<"}\n";
}
}
void GpuPageRequests::Owner()const{require(owner==std::this_thread::get_id(),"page request graphics owner required");}
std::shared_ptr<GpuPageRequests> GpuPageRequests::Create(WGPUDevice d,const GpuFramePlan& p){
    require(d && p.instances && p.instances<=4096 && p.requestCapacity && p.requestCapacity<=64,"page readback plan");
    auto out=std::shared_ptr<GpuPageRequests>(new GpuPageRequests);out->plan=p;
    out->bytes=std::uint64_t(p.instances)*(4+p.requestCapacity)*4;require(out->bytes<=ByteLimit,"page readback byte budget");
    AllocationScope scope(d,out->allocation);
    WGPUBufferDescriptor desc{};desc.size=out->bytes;desc.usage=WGPUBufferUsage_CopyDst|WGPUBufferUsage_MapRead;
    out->staging=wgpuDeviceCreateBuffer(d,&desc);
    require(out->staging,"page request readback allocation");return out;
}
GpuPageRequests::~GpuPageRequests(){if(owner!=std::this_thread::get_id())std::terminate();if(staging)wgpuBufferRelease(staging);}
bool GpuPageRequests::AllocationReady()const{Owner();return allocation->completed.load(std::memory_order_acquire)==ErrorScopeCount && !allocation->failed.load();}
bool GpuPageRequests::AllocationFailed()const{Owner();return allocation->failed.load();}
void GpuPageRequests::Encode(WGPUCommandEncoder encoder,std::shared_ptr<const GpuDrivenFrame> f,GpuPageRequestIdentity id){
    Owner();require(AllocationReady() && !frame && f && encoder,"page request encode state");
    require(f->plan.instances==plan.instances && f->plan.selectionStride==plan.selectionStride && f->plan.requestCapacity==plan.requestCapacity &&
        !f->geometry->source->pageMappings.empty(),"page request source shape");
    require(id.project && id.source && id.frame && id.device==f->geometry->source->deviceGeneration &&
        id.mapping==f->geometry->source->residencyGeneration && id.directory==f->geometry->source->pageDirectoryIdentity,"page request captured identity");
    frame=std::move(f);identity=id;
    const auto stride=std::uint64_t(4+plan.requestCapacity)*4;
    const auto base=std::uint64_t(4+frame->geometry->packing.capacity.bundles*2)*4;
    require(base+stride==std::uint64_t(plan.selectionStride)*4,"page request slice range");
    for(unsigned i=0;i<plan.instances;++i)wgpuCommandEncoderCopyBufferToBuffer(encoder,frame->selected,
        std::uint64_t(i)*plan.selectionStride*4+base,staging,i*stride,stride);
}
void GpuPageRequests::Submitted(){Owner();require(frame && !submitted,"page request submission state");submitted=true;
    traceReadback("request_readback_submitted",identity,bytes);
    auto* retained=new std::shared_ptr<MapState>(map);WGPUBufferMapCallbackInfo cb{};
    cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=retained;
    cb.callback=[](WGPUMapAsyncStatus s,WGPUStringView,void* p,void*){
        auto* state=static_cast<std::shared_ptr<MapState>*>(p);(*state)->success.store(s==WGPUMapAsyncStatus_Success);
        (*state)->done.store(true,std::memory_order_release);delete state;};
    wgpuBufferMapAsync(staging,WGPUMapMode_Read,0,bytes,cb);
}
bool GpuPageRequests::Ready()const{Owner();return submitted && map->done.load(std::memory_order_acquire);}
GpuPageRequestResult GpuPageRequests::Resolve(){Owner();require(Ready() && !resolved,"page request resolution state");resolved=true;
    traceReadback("request_readback_observed",identity,bytes);
    GpuPageRequestResult result;result.identity=identity;
    if(!map->success.load()){result.failed=true;return result;}
    const auto* words=static_cast<const std::uint32_t*>(wgpuBufferGetConstMappedRange(staging,0,bytes));
    if(!words){wgpuBufferUnmap(staging);result.failed=true;return result;}
    // Preallocate before retaining a mapped pointer; no exception can skip unmap.
    try {
        result.pages.reserve(std::min<std::size_t>(frame->geometry->source->ranges.size(),std::size_t(plan.instances)*plan.requestCapacity));
        for(unsigned i=0;i<plan.instances;++i){const auto at=i*(4+plan.requestCapacity);
            require(words[at]<=plan.requestCapacity && words[at+1]<=1,"page request output counter");
            result.overflowInstances+=words[at+1];result.limitedBundles+=words[at+2];
            for(unsigned j=0;j<words[at];++j){const auto id=words[at+4+j];require(id<frame->geometry->source->ranges.size(),"page request output ID");
                if(std::find(result.pages.begin(),result.pages.end(),id)==result.pages.end())result.pages.push_back(id);
            }
        }
    }catch(...){wgpuBufferUnmap(staging);throw;}
    wgpuBufferUnmap(staging);return result;
}
}
