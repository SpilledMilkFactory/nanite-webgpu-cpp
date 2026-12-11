#include "nanite_webgpu/PageResidency.h"
#include <algorithm>
#include <stdexcept>
namespace nanite_webgpu {
void PageResidency::Owner()const{if(owner!=std::this_thread::get_id())throw std::logic_error("page residency owner required");}
PageResidency::PageResidency(std::shared_ptr<const cpu::PagedDirectory> d,std::uint32_t pinned,std::uint32_t fine):directory(std::move(d)){
 if(!directory||!pinned||std::uint64_t(pinned)+fine>directory->Pages().size())throw std::invalid_argument("page residency slot shape");
 auto count=std::count_if(directory->Pages().begin(),directory->Pages().end(),[](const auto& p){return p.Pinned();});if(count!=pinned)throw std::invalid_argument("page residency coarse coverage");
 slots.resize(pinned+fine);resident.resize(directory->Pages().size());for(unsigned i=0;i<pinned;++i)slots[i].pinned=true;
}
std::shared_ptr<const PageSlotLease> PageResidency::Acquire(std::uint32_t id){Owner();if(id>=resident.size())throw std::out_of_range("page slot logical ID");if(resident[id])return {};
 auto slot=std::find_if(slots.begin(),slots.end(),[&](const auto& s){return s.pinned==directory->Pages()[id].Pinned()&&s.lease.expired()&&s.generation<UINT32_MAX;});if(slot==slots.end())return {};
 auto lease=std::make_shared<PageSlotLease>();lease->page=id;lease->slot=std::uint32_t(slot-slots.begin());lease->generation=++slot->generation;slot->lease=lease;slot->pending=lease;return lease;
}
void PageResidency::Publish(std::shared_ptr<const PageSlotLease> lease){Owner();if(!lease||lease->slot>=slots.size()||lease->page>=resident.size()||slots[lease->slot].lease.lock()!=lease||slots[lease->slot].pending.lock()!=lease||slots[lease->slot].generation!=lease->generation)throw std::invalid_argument("stale/foreign page upload lease");resident[lease->page]=lease;slots[lease->slot].pending.reset();}
bool PageResidency::Evict(std::uint32_t id){Owner();if(id>=resident.size())throw std::out_of_range("page eviction logical ID");if(directory->Pages()[id].Pinned()||!resident[id])return false;resident[id].reset();return true;}
bool PageResidency::Resident(std::uint32_t id)const{Owner();return id<resident.size()&&bool(resident[id]);}
std::uint32_t PageResidency::ResidentPages()const{Owner();return std::count_if(resident.begin(),resident.end(),[](const auto& p){return bool(p);});}
std::uint32_t PageResidency::RetiringSlots()const{Owner();std::uint32_t count=0;for(const auto& s:slots)if(auto p=s.lease.lock())count+=s.pending.lock()!=p&&resident[p->page]!=p;return count;}
std::uint32_t PageResidency::Generation(std::uint32_t slot)const{Owner();if(slot>=slots.size())throw std::out_of_range("page physical slot");return slots[slot].generation;}
std::vector<std::shared_ptr<const PageSlotLease>> PageResidency::Capture()const{Owner();for(const auto& p:directory->Pages())if(p.Pinned()&&!resident[p.id])throw std::runtime_error("page snapshot missing coarse coverage");return resident;}
}
