#pragma once
#include "GpuDrivenGeometry.h"
#include "Completion.h"
namespace nanite_webgpu {
// Eight-slot/64MiB transient pool. A generation can be reused only after final
// successful queue completion AND release of every caller/encoding/frame lease.
// No queue submission, waits or event pump. Drain before destruction; on loss the
// owner explicitly retires resources only after destruction/drain of that device.
class GpuFramePool {
 enum class State {Available,Encoding,Prepared,Submitted};
 struct Slot {std::shared_ptr<GpuDrivenFrame> frame;State state=State::Available;SubmissionIdentity submission;CompletionSignal signal;};
 WGPUDevice device;std::thread::id owner=std::this_thread::get_id();
 SubmissionRetirement retirement;std::vector<Slot> slots;std::uint64_t bytes=0;
 void Owner()const;Slot& Find(const std::shared_ptr<GpuDrivenFrame>&);
public:
 explicit GpuFramePool(WGPUDevice);
 ~GpuFramePool();
 std::shared_ptr<GpuDrivenFrame> Acquire(const GpuFramePlan&,std::shared_ptr<const GpuDrivenGeometry>);
 void PrepareSubmission(const std::shared_ptr<GpuDrivenFrame>&,std::uint64_t domain,std::span<const std::shared_ptr<const void>> extraLeases={});
 void Submitted(WGPUQueue,const std::shared_ptr<GpuDrivenFrame>&); // AFTER host submit
 void AbandonAfterEncoderDiscard(const std::shared_ptr<GpuDrivenFrame>&);
 void Pump();void TrimCompleted();
 void RetireDestroyedDevice(std::uint64_t generation);
 bool Pending()const;std::uint64_t Bytes()const;
};
}
