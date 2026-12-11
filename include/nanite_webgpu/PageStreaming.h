#pragma once
#include "DecodedGeometryPage.h"
#include "RuntimeIdentity.h"
#include <functional>
#include <map>
#include <thread>
namespace nanite_webgpu {
struct PageReadRequest {
 std::uint64_t registration=0,sequence=0;std::uint32_t page=0;
 cpu::Digest directory{};std::uint64_t owner=0;
 bool operator==(const PageReadRequest&)const=default;
};
struct PageUploadOperations {
 std::function<bool()> ready;
 std::function<bool(std::uint32_t)> resident,failed,evict;
 std::function<bool(std::shared_ptr<const cpu::DecodedGeometryPage>)> stage;
};
struct PageStreamingStatistics {std::uint64_t requested=0,duplicates=0,backpressure=0,uploaded=0,failed=0,evicted=0;std::uint32_t pending=0;};
// One immutable source. Consumer shares <=2 read starts and <=2 upload starts per
// pump across its <=8 sources, IO/decode scheduling and budget leases. No hidden
// filesystem, threads, queue waits or GPU context. Fine demand comes from delayed
// GPU requests. Only complete pinned-root coverage may publish a GPU snapshot.
class PageStreaming {
 enum class State {Queued,Reading,Decoded,Uploading};
 struct Pending {State state=State::Queued;PageReadRequest request;std::shared_ptr<const cpu::DecodedGeometryPage> decoded;};
 std::shared_ptr<const cpu::PagedDirectory> directory;const std::uint64_t nonce=NextRuntimeIdentity();std::uint64_t registration,sequence=1,clock=0;
 std::map<std::uint32_t,Pending> pending;std::vector<std::uint64_t> age;
 std::vector<bool> failed;bool canceled=false;std::thread::id owner=std::this_thread::get_id();PageStreamingStatistics statistics;
 void Owner()const;
public:
 PageStreaming(std::shared_ptr<const cpu::PagedDirectory>,std::uint64_t uniqueRegistration);
 // Caller starts with Roots(), then Demand() from validated matching GPU receipt.
 void Roots();void Demand(std::span<const std::uint32_t> pages);
 std::vector<PageReadRequest> TakeReads(unsigned sharedStartsRemaining);
 bool CompleteRead(PageReadRequest,std::shared_ptr<const cpu::DecodedGeometryPage>);
 bool FailRead(PageReadRequest); // terminal integrity failure; no implicit retry
 unsigned Pump(const PageUploadOperations&,unsigned sharedUploadsRemaining);
 bool CoarseReady(const PageUploadOperations&)const;
 bool Failed()const;void Cancel();
 PageStreamingStatistics Statistics()const;
};
}
