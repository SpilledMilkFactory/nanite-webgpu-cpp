#include "nanite_webgpu/GraphicsOperations.h"
#include <array>
#include <stdexcept>
namespace nanite_webgpu {
void EncodeSelection(const GpuFramePlan& p,const CutCapacity& capacity,std::span<const GpuSelectionInstance> input,
 std::span<const std::uint32_t> mapping,bool parallel,const GraphicsOperations& ops) {
 auto require=[](bool b,const char* why){if(!b)throw std::invalid_argument(why);};
 require(ops.write && ops.dispatch,"missing graphics operations");
 require(p.instances && p.instances<=4096 && p.batches && p.batches<=1024 &&
 p.primitives && p.primitives<=1024 && p.primitives==capacity.primitiveIndices.size() &&
 input.size()==p.instances && mapping.size()==std::uint64_t(p.instances)*p.primitives &&
 p.reservations.size()==p.batches,"selection operation shape");
 require(capacity.bundles&&capacity.bundles<=262144&&p.requestCapacity<=64&&
 p.selectionStride==4+2*capacity.bundles+(p.requestCapacity?4+p.requestCapacity:0)&&
 p.instanceBytes==std::uint64_t(p.instances)*sizeof(GpuSelectionInstance)&&
 p.mappingBytes==(mapping.size()+p.batches)*16ull&&p.selectionBytes==std::uint64_t(p.instances)*p.selectionStride*4&&
 p.indirectBytes==p.batches*16ull&&p.referenceBytes>=16&&p.referenceBytes<=(64ull<<20)&&p.totalBytes<=(64ull<<20)&&
 p.totalBytes==p.instanceBytes+p.mappingBytes+p.selectionBytes+p.referenceBytes+p.indirectBytes+16&&
 mapping.size()<=8000000ull/p.batches,"selection operation resource plan");
 std::vector<std::array<std::uint32_t,4>> rows(mapping.size()+p.batches);
 std::vector<std::uint64_t> required(p.batches);
 for(std::size_t i=0;i<mapping.size();++i) {
  require(mapping[i]<p.batches,"selection batch reference");rows[i][0]=mapping[i];
  const auto n=capacity.primitiveIndices[i%p.primitives];
  require(n<=UINT32_MAX-required[mapping[i]],"selection reservation overflow");required[mapping[i]]+=n;
 }
 std::uint64_t cursor=0;
 for(unsigned b=0;b<p.batches;++b){const auto& r=p.reservations[b];
  require(r.firstVertex==cursor && r.capacity<=UINT32_MAX-cursor && required[b]<=r.capacity,"selection changed reservation");cursor+=r.capacity;
  rows[mapping.size()+b]={r.firstVertex,r.capacity,0,0};
 }
 require(input.size_bytes()==p.instanceBytes && rows.size()*16==p.mappingBytes,"selection upload sizes");
 const std::array<std::uint32_t,4> config{p.instances,p.primitives,p.batches,p.selectionStride};
 ops.write(SelectionBuffer::Instances,std::as_bytes(input));
 ops.write(SelectionBuffer::Mappings,std::as_bytes(std::span(rows)));
 ops.write(SelectionBuffer::Configuration,std::as_bytes(std::span(config)));
 ops.dispatch(SelectionStage::Select,(p.instances+63)/64,1);
 ops.dispatch(SelectionStage::Prefix,(p.batches+63)/64,1);
 ops.dispatch(parallel?SelectionStage::ParallelEmit:SelectionStage::Emit,parallel?p.instances:(p.instances+63)/64,parallel?p.primitives:1);
}
}
