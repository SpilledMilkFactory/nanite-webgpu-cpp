#pragma once
#include <atomic>
#include <cstdint>
#include <stdexcept>
namespace nanite_webgpu {
// Process-local identity only, never persisted or used as a native GPU pointer.
inline std::uint64_t NextRuntimeIdentity() {
 static std::atomic<std::uint64_t> next{1};auto value=next.load();
 do{if(value==UINT64_MAX)throw std::overflow_error("runtime identity exhausted");}while(!next.compare_exchange_weak(value,value+1));return value;
}
}
