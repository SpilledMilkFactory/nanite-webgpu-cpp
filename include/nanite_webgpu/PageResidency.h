#pragma once
#include "GeometryPages.h"
#include <thread>
namespace nanite_webgpu {
struct PageSlotLease {std::uint32_t page=0,slot=0,generation=0;};
// Pure slot/mapping ownership; the graphics adapter owns physical buffers and
// retains Capture() through every encoded/submitted GPU consumer. Eviction only
// affects future snapshots. Weak slots never imply queue/frame-number completion.
class PageResidency {
 struct Slot {std::uint32_t generation=0;bool pinned=false;std::weak_ptr<const PageSlotLease> lease,pending;};
 std::thread::id owner=std::this_thread::get_id();
 std::shared_ptr<const cpu::PagedDirectory> directory;
 std::vector<Slot> slots;std::vector<std::shared_ptr<const PageSlotLease>> resident;
 void Owner()const;
public:
 PageResidency(std::shared_ptr<const cpu::PagedDirectory>,std::uint32_t pinnedSlots,std::uint32_t fineSlots);
 std::shared_ptr<const PageSlotLease> Acquire(std::uint32_t page);
 void Publish(std::shared_ptr<const PageSlotLease>);
 bool Evict(std::uint32_t page);bool Resident(std::uint32_t page)const;
 std::uint32_t ResidentPages()const;std::uint32_t RetiringSlots()const;
 std::uint32_t Generation(std::uint32_t slot)const;
 std::vector<std::shared_ptr<const PageSlotLease>> Capture()const;
};
}
