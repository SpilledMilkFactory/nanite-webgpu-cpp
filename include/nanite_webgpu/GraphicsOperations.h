#pragma once
#include "GpuFramePlan.h"
#include <functional>
namespace nanite_webgpu {
enum class SelectionBuffer {Instances,Mappings,Configuration};
enum class SelectionStage {Select,Prefix,Emit,ParallelEmit};
// Immediate synchronous adapter, supplied for this call. The consumer resolves
// these semantic slots to validated handles and owns encoding/submission. Borrowed
// upload bytes expire on return from write; asynchronous adapters copy them.
// Exceptions abort encoding. The caller discards any partial encoder on failure.
struct GraphicsOperations {
 std::function<void(SelectionBuffer,std::span<const std::byte>)> write;
 std::function<void(SelectionStage,std::uint32_t,std::uint32_t)> dispatch;
};
// No CPU per-bundle selection, readback, wait, device or worker ownership.
void EncodeSelection(const GpuFramePlan&,const CutCapacity&,std::span<const GpuSelectionInstance>,
 std::span<const std::uint32_t> mapping,bool parallelEmission,const GraphicsOperations&);
}
