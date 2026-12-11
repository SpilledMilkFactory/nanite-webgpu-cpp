#include "nanite_webgpu/webgpu/GpuFramePool.h"
#include <algorithm>
#include <stdexcept>
namespace nanite_webgpu {
namespace {bool same(const GpuFramePlan& a,const GpuFramePlan& b){
 if(a.instances!=b.instances||a.primitives!=b.primitives||a.batches!=b.batches||a.selectionStride!=b.selectionStride||a.requestCapacity!=b.requestCapacity||a.totalBytes!=b.totalBytes||a.instanceBytes!=b.instanceBytes||a.mappingBytes!=b.mappingBytes||a.selectionBytes!=b.selectionBytes||a.referenceBytes!=b.referenceBytes||a.indirectBytes!=b.indirectBytes||a.reservations.size()!=b.reservations.size())return false;
 for(unsigned i=0;i<a.reservations.size();++i)if(a.reservations[i].firstVertex!=b.reservations[i].firstVertex||a.reservations[i].capacity!=b.reservations[i].capacity)return false;return true;
}}
GpuFramePool::GpuFramePool(WGPUDevice d):device(d){if(!d)throw std::invalid_argument("frame pool device required");slots.reserve(8);}
GpuFramePool::~GpuFramePool(){if(owner!=std::this_thread::get_id()||std::any_of(slots.begin(),slots.end(),[](const auto& s){return s.state!=State::Available;}))std::terminate();}
void GpuFramePool::Owner()const{if(owner!=std::this_thread::get_id())throw std::logic_error("frame pool owner required");}
GpuFramePool::Slot& GpuFramePool::Find(const std::shared_ptr<GpuDrivenFrame>& f){Owner();auto p=std::find_if(slots.begin(),slots.end(),[&](const auto& s){return s.frame==f;});if(p==slots.end())throw std::invalid_argument("foreign pool frame");return *p;}
void GpuFramePool::Pump(){Owner();retirement.Pump();for(auto& s:slots)if(s.state==State::Submitted&&s.signal.Succeeded()&&s.frame.use_count()==1){s.frame->ReuseAfterCompletion();s.state=State::Available;}}
std::shared_ptr<GpuDrivenFrame> GpuFramePool::Acquire(const GpuFramePlan& p,std::shared_ptr<const GpuDrivenGeometry> g){Owner();Pump();if(retirement.Faulted())throw std::runtime_error("frame pool completion fault");
 for(auto& s:slots)if(s.state==State::Available&&s.frame.use_count()==1&&s.frame->geometry==g&&same(s.frame->plan,p)){s.state=State::Encoding;return s.frame;}
 if(slots.size()>=8||p.totalBytes>(64ull<<20)-bytes)TrimCompleted();
 if(slots.size()>=8||p.totalBytes>(64ull<<20)-bytes)throw std::runtime_error("frame pool transient/backlog limit");
 auto frame=GpuDrivenFrame::Create(device,p,std::move(g));slots.push_back({frame,State::Encoding,{},{}});bytes+=p.totalBytes;return frame;
}
void GpuFramePool::PrepareSubmission(const std::shared_ptr<GpuDrivenFrame>& f,std::uint64_t domain,std::span<const std::shared_ptr<const void>> extra){auto& s=Find(f);if(s.state!=State::Encoding||!f->encoded)throw std::logic_error("frame preparation state");if(extra.size()>16)throw std::invalid_argument("frame extra lease bound");std::vector<std::shared_ptr<const void>> leases(extra.begin(),extra.end());leases.push_back(f);s.submission=retirement.Retain(domain,f->geometry->source->deviceGeneration,f->plan.totalBytes,std::move(leases));s.state=State::Prepared;}
void GpuFramePool::Submitted(WGPUQueue q,const std::shared_ptr<GpuDrivenFrame>& f){auto& s=Find(f);if(s.state!=State::Prepared)throw std::logic_error("frame submission state");s.state=State::Submitted;s.signal=ObserveSubmittedWork(q,retirement,s.submission);}
void GpuFramePool::AbandonAfterEncoderDiscard(const std::shared_ptr<GpuDrivenFrame>& f){auto& s=Find(f);if(s.state!=State::Encoding&&s.state!=State::Prepared)throw std::logic_error("submitted pool frame cannot be abandoned");if(s.state==State::Prepared)retirement.AbandonAfterEncoderDiscard(s.submission);s.frame->ReuseAfterCompletion();s.state=State::Available;}
void GpuFramePool::TrimCompleted(){Owner();Pump();for(auto p=slots.begin();p!=slots.end();)if(p->state==State::Available&&p->frame.use_count()==1){bytes-=p->frame->plan.totalBytes;p=slots.erase(p);}else ++p;}
void GpuFramePool::RetireDestroyedDevice(std::uint64_t generation){Owner();retirement.RetireDestroyedDevice(generation);for(auto p=slots.begin();p!=slots.end();)if(p->frame->geometry->source->deviceGeneration==generation){bytes-=p->frame->plan.totalBytes;p=slots.erase(p);}else ++p;}
bool GpuFramePool::Pending()const{Owner();return !retirement.Empty();}
std::uint64_t GpuFramePool::Bytes()const{Owner();return bytes;}
}
