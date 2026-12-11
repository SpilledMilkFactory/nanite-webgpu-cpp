#pragma once
// Independent NG1 feasibility fixture. No DwarfEngine includes or libraries.
// This does not implement a production rasterizer or establish full PBR parity.
#include <webgpu/webgpu.h>
#ifdef NANITE_WEBGPU_WGPU
#include <webgpu/wgpu.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool b,const char* message){if(!b)throw std::runtime_error(message);}
WGPUStringView text(const std::string& s){return {s.data(),s.size()};}
std::string str(WGPUStringView v){return std::string(v.data?v.data:"",v.data?v.length:0);}
struct Gpu {
 WGPUInstance instance=nullptr;WGPUAdapter adapter=nullptr;WGPUDevice device=nullptr;WGPUQueue queue=nullptr;
 std::atomic<unsigned> errors=0;bool done=false,success=false;WGPUErrorType scopeType=WGPUErrorType_NoError;std::string scopeMessage;
 std::vector<WGPUBuffer> buffers;std::vector<WGPUTexture> textures;std::vector<WGPUTextureView> views;
 std::vector<WGPUShaderModule> modules;std::vector<WGPUComputePipeline> computes;std::vector<WGPURenderPipeline> renders;
 std::vector<WGPUBindGroup> groups;std::vector<WGPUBindGroupLayout> layouts;
 ~Gpu(){
  for(auto v:groups)wgpuBindGroupRelease(v);
  for(auto v:computes)wgpuComputePipelineRelease(v);
  for(auto v:renders)wgpuRenderPipelineRelease(v);
  for(auto v:layouts)wgpuBindGroupLayoutRelease(v);
  for(auto v:modules)wgpuShaderModuleRelease(v);
  for(auto v:views)wgpuTextureViewRelease(v);
  for(auto v:textures)wgpuTextureRelease(v);
  for(auto v:buffers)wgpuBufferRelease(v);
  if(queue)wgpuQueueRelease(queue);
  if(device){wgpuDeviceDestroy(device);wgpuDeviceRelease(device);}
  if(instance)wgpuInstanceProcessEvents(instance);
  if(adapter)wgpuAdapterRelease(adapter);
  if(instance)wgpuInstanceRelease(instance);
 }
 void pump(){
#ifdef NANITE_WEBGPU_WGPU
  if(device)wgpuDevicePoll(device,false,nullptr);
#endif
  wgpuInstanceProcessEvents(instance);
 }
 void wait(){auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
  while(!done && std::chrono::steady_clock::now()<deadline){pump();std::this_thread::sleep_for(std::chrono::milliseconds(1));}
  // Pending callback userdata must not outlive this process on timeout.
  if(!done){std::cerr<<"FAIL GPU callback timeout\n";std::_Exit(2);}
 }
 std::vector<WGPUFeatureName> optional(){
#ifdef NANITE_WEBGPU_WGPU
  return {static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64),static_cast<WGPUFeatureName>(WGPUNativeFeature_ShaderInt64AtomicMinMax)};
#else
  return {WGPUFeatureName_AtomicVec2uMinMax};
#endif
 }
 template<class F>void until(F ready){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(20);while(!ready() && std::chrono::steady_clock::now()<end){pump();std::this_thread::yield();}require(ready(),"GPU allocation deadline");}
 void init(bool enabled){
  instance=wgpuCreateInstance(nullptr);require(instance,"instance creation failed");
  WGPURequestAdapterOptions options{};options.backendType=WGPUBackendType_Vulkan;options.powerPreference=WGPUPowerPreference_HighPerformance;
  WGPURequestAdapterCallbackInfo a{};a.mode=WGPUCallbackMode_AllowProcessEvents;a.userdata1=this;
  a.callback=[](WGPURequestAdapterStatus s,WGPUAdapter v,WGPUStringView m,void* p,void*){auto& g=*static_cast<Gpu*>(p);g.adapter=v;g.success=s==WGPURequestAdapterStatus_Success;g.done=true;if(!g.success)std::cerr<<str(m)<<'\n';};
  done=false;wgpuInstanceRequestAdapter(instance,&options,a);wait();require(success && adapter,"Vulkan adapter unavailable; no pass/skip substitution");
  WGPUAdapterInfo info{};wgpuAdapterGetInfo(adapter,&info);
  std::cout<<"ADAPTER device="<<str(info.device)<<" description="<<str(info.description)<<" vendor="<<info.vendorID<<" device_id="<<info.deviceID<<" backend="<<int(info.backendType)<<'\n';

  wgpuAdapterInfoFreeMembers(info);
  auto features=optional();for(auto f:features){std::cout<<"FEATURE "<<unsigned(f)<<" available="<<wgpuAdapterHasFeature(adapter,f)<<" requested="<<enabled<<'\n';require(!enabled || wgpuAdapterHasFeature(adapter,f),"required atomic feature unavailable");}
  WGPUDeviceDescriptor descriptor=WGPU_DEVICE_DESCRIPTOR_INIT;
  if(enabled){descriptor.requiredFeatureCount=features.size();descriptor.requiredFeatures=features.data();}
  descriptor.uncapturedErrorCallbackInfo.userdata1=this;
  descriptor.uncapturedErrorCallbackInfo.callback=[](WGPUDevice const*,WGPUErrorType,WGPUStringView m,void* p,void*){static_cast<Gpu*>(p)->errors++;std::cerr<<"UNEXPECTED "<<str(m)<<'\n';};
  WGPURequestDeviceCallbackInfo d{};d.mode=WGPUCallbackMode_AllowProcessEvents;d.userdata1=this;
  d.callback=[](WGPURequestDeviceStatus s,WGPUDevice v,WGPUStringView m,void* p,void*){auto& g=*static_cast<Gpu*>(p);g.device=v;g.success=s==WGPURequestDeviceStatus_Success;g.done=true;if(!g.success)std::cerr<<str(m)<<'\n';};
  done=false;wgpuAdapterRequestDevice(adapter,&descriptor,d);wait();require(success && device,"device request failed");queue=wgpuDeviceGetQueue(device);
  for(auto f:features)require(bool(wgpuDeviceHasFeature(device,f))==enabled,"device feature admission mismatch");
 }
 WGPUBuffer buffer(uint64_t bytes,WGPUBufferUsage usage){WGPUBufferDescriptor d{};d.size=bytes;d.usage=usage;auto b=wgpuDeviceCreateBuffer(device,&d);require(b,"buffer allocation");buffers.push_back(b);return b;}
 WGPUShaderModule shader(const std::string& s){WGPUShaderSourceWGSL w{};w.chain.sType=WGPUSType_ShaderSourceWGSL;w.code=text(s);WGPUShaderModuleDescriptor d{};d.nextInChain=&w.chain;auto m=wgpuDeviceCreateShaderModule(device,&d);require(m,"shader allocation");modules.push_back(m);pump();require(errors==0,"shader validation failed; command encoding stopped");return m;}
 WGPUComputePipeline compute(const std::string& s){WGPUComputePipelineDescriptor d{};d.compute.module=shader(s);d.compute.entryPoint={"main",4};auto p=wgpuDeviceCreateComputePipeline(device,&d);require(p,"compute pipeline allocation");computes.push_back(p);pump();require(errors==0,"compute validation failed; command encoding stopped");return p;}
 WGPUBindGroup bind(WGPUComputePipeline p,std::span<const WGPUBindGroupEntry> entries){auto l=wgpuComputePipelineGetBindGroupLayout(p,0);require(l,"bind layout");layouts.push_back(l);WGPUBindGroupDescriptor d{};d.layout=l;d.entryCount=entries.size();d.entries=entries.data();auto b=wgpuDeviceCreateBindGroup(device,&d);require(b,"bind allocation");groups.push_back(b);return b;}
 void submit(WGPUCommandEncoder e){auto c=wgpuCommandEncoderFinish(e,nullptr);require(c,"command finish");wgpuQueueSubmit(queue,1,&c);wgpuCommandBufferRelease(c);wgpuCommandEncoderRelease(e);}
 std::vector<uint32_t> read(WGPUBuffer b,uint64_t bytes){auto s=buffer(bytes,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst);auto e=wgpuDeviceCreateCommandEncoder(device,nullptr);wgpuCommandEncoderCopyBufferToBuffer(e,b,0,s,0,bytes);submit(e);return map(s,bytes);}
 std::vector<uint32_t> map(WGPUBuffer b,uint64_t bytes){done=false;success=false;WGPUBufferMapCallbackInfo c{};c.mode=WGPUCallbackMode_AllowProcessEvents;c.userdata1=this;c.callback=[](WGPUMapAsyncStatus s,WGPUStringView m,void* p,void*){auto& g=*static_cast<Gpu*>(p);g.success=s==WGPUMapAsyncStatus_Success;g.done=true;if(!g.success)std::cerr<<str(m)<<'\n';};wgpuBufferMapAsync(b,WGPUMapMode_Read,0,bytes,c);wait();require(success,"readback map failed");auto data=wgpuBufferGetConstMappedRange(b,0,bytes);require(data,"mapped bytes unavailable");std::vector<uint32_t> out(bytes/4);std::memcpy(out.data(),data,bytes);wgpuBufferUnmap(b);require(errors==0,"unexpected GPU validation errors");return out;}
 bool rejected(const std::string& s){wgpuDevicePushErrorScope(device,WGPUErrorFilter_Validation);compute(s);done=false;scopeMessage.clear();WGPUPopErrorScopeCallbackInfo cb{};cb.mode=WGPUCallbackMode_AllowProcessEvents;cb.userdata1=this;cb.callback=[](WGPUPopErrorScopeStatus status,WGPUErrorType type,WGPUStringView message,void* ptr,void*){auto& g=*static_cast<Gpu*>(ptr);g.success=status==WGPUPopErrorScopeStatus_Success;g.scopeType=type;g.scopeMessage=str(message);g.done=true;};wgpuDevicePopErrorScope(device,cb);wait();require(success,"error scope callback failed");std::cout<<"VALIDATION "<<scopeMessage<<'\n';return scopeType==WGPUErrorType_Validation;}
};
}
