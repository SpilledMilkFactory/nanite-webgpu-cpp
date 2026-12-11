#pragma once
#include "nanite_webgpu/Completion.h"
#include <webgpu/webgpu.h>
namespace nanite_webgpu {
// No submit or polling here: call only AFTER host submitted the final consumer.
// State survives delayed callbacks; only SubmissionRetirement::Pump frees leases.
inline CompletionSignal ObserveSubmittedWork(WGPUQueue queue,SubmissionRetirement& retirement,SubmissionIdentity id) {
 if(!queue)throw std::invalid_argument("missing queue");
 auto signal=retirement.Submitted(id);auto retained=std::make_unique<CompletionSignal>(signal);
 WGPUQueueWorkDoneCallbackInfo cb{};cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=retained.release();
 cb.callback=[](WGPUQueueWorkDoneStatus status,WGPUStringView,void* p,void*) {
  std::unique_ptr<CompletionSignal> signal(static_cast<CompletionSignal*>(p));signal->Complete(status==WGPUQueueWorkDoneStatus_Success);
 };
 wgpuQueueOnSubmittedWorkDone(queue,cb);return signal;
}
}
