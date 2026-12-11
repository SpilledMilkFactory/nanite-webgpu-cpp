#include "nanite_webgpu/Completion.h"
#include <algorithm>
#include <stdexcept>
namespace nanite_webgpu {
void SubmissionRetirement::Owner()const{if(owner!=std::this_thread::get_id())throw std::logic_error("submission owner required");}
SubmissionRetirement::SubmissionRetirement(){batches.reserve(8);}
SubmissionRetirement::~SubmissionRetirement(){if(owner!=std::this_thread::get_id() || !batches.empty())std::terminate();}
SubmissionRetirement::Batch& SubmissionRetirement::Find(SubmissionIdentity id){Owner();auto p=std::find_if(batches.begin(),batches.end(),[&](const auto& b){return b.identity==id;});if(p==batches.end())throw std::invalid_argument("stale/foreign submission");return *p;}
SubmissionIdentity SubmissionRetirement::Retain(std::uint64_t domain,std::uint64_t device,std::uint64_t charged,std::vector<std::shared_ptr<const void>> leases){
 Owner();Pump();if(closed||faulted||!domain||!device||!charged||charged>(64ull<<20)-bytes||batches.size()>=8||next==UINT64_MAX||leases.empty()||std::any_of(leases.begin(),leases.end(),[](const auto& p){return !p;}))throw std::runtime_error("submission admission rejected");
 Batch b;b.identity={domain,device,next,registry};b.bytes=charged;b.leases=std::move(leases);b.signal=std::make_shared<CompletionSignal::State>();
 batches.push_back(std::move(b));bytes+=charged;++next;return batches.back().identity;
}
CompletionSignal SubmissionRetirement::Submitted(SubmissionIdentity id){auto& b=Find(id);if(b.submitted)throw std::logic_error("duplicate submission");b.submitted=true;return CompletionSignal(b.signal);}
void SubmissionRetirement::AbandonAfterEncoderDiscard(SubmissionIdentity id){auto& b=Find(id);if(b.submitted)throw std::logic_error("cannot abandon submitted work");bytes-=b.bytes;batches.erase(std::find_if(batches.begin(),batches.end(),[&](const auto& v){return v.identity==id;}));}
void SubmissionRetirement::Close(){Owner();closed=true;}
void SubmissionRetirement::Pump(){Owner();for(auto p=batches.begin();p!=batches.end();){const auto result=p->signal->result.load(std::memory_order_acquire);if(p->submitted&&result==1){bytes-=p->bytes;p=batches.erase(p);}else {if(result==2)faulted=true;++p;}}}
void SubmissionRetirement::RetireDestroyedDevice(std::uint64_t device){Owner();if(!device)throw std::invalid_argument("zero device identity");for(auto p=batches.begin();p!=batches.end();)if(p->identity.device==device){bytes-=p->bytes;p=batches.erase(p);}else ++p;}
bool SubmissionRetirement::Faulted()const{Owner();return faulted;}
bool SubmissionRetirement::Empty()const{Owner();return batches.empty();}
std::uint64_t SubmissionRetirement::ChargedBytes()const{Owner();return bytes;}
}
