#pragma once
#include <atomic>
#include "RuntimeIdentity.h"
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
namespace nanite_webgpu {
// Callback-safe independent state. Never releases resources or enters a registry.
class CompletionSignal {
 struct State {std::atomic<unsigned> result=0;};
 std::shared_ptr<State> state;
 explicit CompletionSignal(std::shared_ptr<State> s):state(std::move(s)){}
 friend class SubmissionRetirement;
public:
 CompletionSignal()=default;
 bool Valid()const noexcept{return bool(state);}
 bool Succeeded()const noexcept{return state&&state->result.load(std::memory_order_acquire)==1;}
 // false means duplicate/invalid notification; failure never qualifies safe reuse.
 bool Complete(bool success)const noexcept {if(!state)return false;unsigned pending=0;return state->result.compare_exchange_strong(pending,success?1u:2u,std::memory_order_release);}
};
struct SubmissionIdentity {
 std::uint64_t domain=0,device=0,serial=0,registry=0;
 bool operator==(const SubmissionIdentity&)const=default;
};
// All mutation/resource destruction is on the constructing owner. Retains exact
// snapshots/modules/admission leases through final consuming submission. Caller
// supplies actual queue completion; a CPU frame number is never sufficient.
// Destroy only after Drain/Pump has retired every submitted or abandoned encoding.
class SubmissionRetirement {
 struct Batch {SubmissionIdentity identity;std::uint64_t bytes=0;bool submitted=false;
  std::shared_ptr<CompletionSignal::State> signal;std::vector<std::shared_ptr<const void>> leases;};
 std::thread::id owner=std::this_thread::get_id();
 std::vector<Batch> batches;const std::uint64_t registry=NextRuntimeIdentity();std::uint64_t next=1,bytes=0;bool closed=false,faulted=false;
 void Owner()const;
 Batch& Find(SubmissionIdentity);
public:
 SubmissionRetirement();
 ~SubmissionRetirement();
 SubmissionRetirement(const SubmissionRetirement&)=delete;
 SubmissionRetirement& operator=(const SubmissionRetirement&)=delete;
 SubmissionIdentity Retain(std::uint64_t domain,std::uint64_t device,std::uint64_t chargedBytes,
  std::vector<std::shared_ptr<const void>> exactLeases);
 CompletionSignal Submitted(SubmissionIdentity); // call AFTER successful host submit
 // Only after all unsubmitted command encoders/buffers referencing these leases
 // have been discarded. Rejects submitted work, stale and foreign identities.
 void AbandonAfterEncoderDiscard(SubmissionIdentity);
 void Close(); // prevents admission, retains pending resources
 void Pump(); // success signals retire; failed/pending remain charged
 // Caller has destroyed/drained the captured device, so no GPU work can reach it.
 // Explicit recovery after device loss, never a timeout-based completion shortcut.
 void RetireDestroyedDevice(std::uint64_t device);
 bool Faulted()const;bool Empty()const;std::uint64_t ChargedBytes()const;
};
}
