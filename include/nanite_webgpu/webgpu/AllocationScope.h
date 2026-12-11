#pragma once
#include "GpuDrivenGeometry.h"
namespace nanite_webgpu {
// Allocate callback ownership before pushing native scopes, so C++ allocation
// failure cannot leak an unmatched scope or leave callbacks pointing at stack data.
class AllocationScope {
 WGPUDevice device;
 std::array<std::unique_ptr<std::shared_ptr<GpuAllocationStatus>>,ErrorScopeCount> callbacks;
public:
 AllocationScope(WGPUDevice d,std::shared_ptr<GpuAllocationStatus> state):device(d) {
  for(auto& p:callbacks)p=std::make_unique<std::shared_ptr<GpuAllocationStatus>>(state);
  for(auto filter:ErrorFilters)wgpuDevicePushErrorScope(device,filter);
 }
 ~AllocationScope(){for(auto& p:callbacks){WGPUPopErrorScopeCallbackInfo cb{};cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=p.release();
 cb.callback=[](WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView,void* data,void*){
  std::unique_ptr<std::shared_ptr<GpuAllocationStatus>> retained(static_cast<std::shared_ptr<GpuAllocationStatus>*>(data));
  if(status!=WGPUPopErrorScopeStatus_Success||type!=WGPUErrorType_NoError)(*retained)->failed.store(true);
  (*retained)->completed.fetch_add(1,std::memory_order_release);
 };wgpuDevicePopErrorScope(device,cb);}}
 AllocationScope(const AllocationScope&)=delete;
 AllocationScope& operator=(const AllocationScope&)=delete;
};
}
