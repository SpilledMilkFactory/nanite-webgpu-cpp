#include "nanite_webgpu/PageStreaming.h"
#include <algorithm>
#include <stdexcept>
namespace nanite_webgpu {
void PageStreaming::Owner()const{if(owner!=std::this_thread::get_id())throw std::logic_error("page streaming owner required");}
PageStreaming::PageStreaming(std::shared_ptr<const cpu::PagedDirectory> d,std::uint64_t r):directory(std::move(d)),registration(r){if(!directory||!registration)throw std::invalid_argument("page registration identity");age.resize(directory->Pages().size());failed.resize(age.size());}
void PageStreaming::Roots(){Owner();std::vector<std::uint32_t> roots;for(const auto& p:directory->Pages())if(p.Pinned())roots.push_back(p.id);Demand(roots);}
void PageStreaming::Demand(std::span<const std::uint32_t> pages){Owner();if(canceled)return;if(clock==UINT64_MAX)throw std::overflow_error("streaming age exhausted");++clock;
 for(auto id:pages)if(id>=age.size())throw std::invalid_argument("page demand out of range");
 for(auto id:pages){age[id]=clock;if(failed[id])continue;if(pending.contains(id)){++statistics.duplicates;continue;}if(pending.size()>=64){++statistics.backpressure;continue;}pending.emplace(id,Pending{});++statistics.requested;}
}
std::vector<PageReadRequest> PageStreaming::TakeReads(unsigned starts){Owner();if(starts>2)throw std::invalid_argument("read start budget");std::vector<PageReadRequest> result;if(canceled)return result;
 for(int pinned=1;pinned>=0;--pinned)for(auto& [id,p]:pending)if(result.size()<starts && p.state==State::Queued && directory->Pages()[id].Pinned()==bool(pinned)) {
  if(sequence==UINT64_MAX)throw std::overflow_error("page request identity exhausted");p.request={registration,sequence++,id,directory->Identity(),nonce};p.state=State::Reading;result.push_back(p.request);
 }return result;
}
bool PageStreaming::CompleteRead(PageReadRequest r,std::shared_ptr<const cpu::DecodedGeometryPage> page){Owner();if(canceled)return false;auto p=pending.find(r.page);if(r.registration!=registration||r.directory!=directory->Identity()||p==pending.end()||p->second.state!=State::Reading||p->second.request!=r)return false;
 if(!page||page->Id()!=r.page||&page->Directory()!=directory.get())throw std::invalid_argument("page completion semantic identity");p->second.decoded=std::move(page);p->second.state=State::Decoded;return true;
}
bool PageStreaming::FailRead(PageReadRequest r){Owner();auto p=pending.find(r.page);if(canceled||r.registration!=registration||r.directory!=directory->Identity()||p==pending.end()||p->second.state!=State::Reading||p->second.request!=r)return false;failed[r.page]=true;pending.erase(p);++statistics.failed;return true;}
unsigned PageStreaming::Pump(const PageUploadOperations& ops,unsigned remaining){Owner();if(remaining>2||!ops.ready||!ops.resident||!ops.failed||!ops.evict||!ops.stage)throw std::invalid_argument("page upload operations/budget");if(canceled||!ops.ready())return 0;unsigned uploads=0;
 for(auto p=pending.begin();p!=pending.end();){auto id=p->first;auto& work=p->second;
  if(ops.resident(id)){if(work.state==State::Uploading)++statistics.uploaded;p=pending.erase(p);continue;}
  if(ops.failed(id)){failed[id]=true;++statistics.failed;p=pending.erase(p);continue;}
  if(work.state==State::Decoded&&uploads<remaining){if(ops.stage(work.decoded)){work.decoded.reset();work.state=State::Uploading;++uploads;}else{
   ++statistics.backpressure;std::uint32_t victim=UINT32_MAX;std::uint64_t oldest=UINT64_MAX;for(const auto& e:directory->Pages())if(!e.Pinned()&&ops.resident(e.id)&&age[e.id]<oldest){victim=e.id;oldest=age[e.id];}
   if(victim!=UINT32_MAX&&ops.evict(victim))++statistics.evicted;
  }}++p;
 }return uploads;
}
bool PageStreaming::CoarseReady(const PageUploadOperations& ops)const{Owner();if(canceled||!ops.ready||!ops.resident||!ops.ready())return false;for(const auto& p:directory->Pages())if(p.Pinned()&&!ops.resident(p.id))return false;return true;}
bool PageStreaming::Failed()const{Owner();return std::any_of(directory->Pages().begin(),directory->Pages().end(),[&](const auto& e){return e.Pinned()&&failed[e.id];});}
void PageStreaming::Cancel(){Owner();canceled=true;pending.clear();}
PageStreamingStatistics PageStreaming::Statistics()const{Owner();auto result=statistics;result.pending=pending.size();return result;}
}
