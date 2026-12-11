#include "RuntimeFixture.h"
#include "nanite_webgpu/GraphicsOperations.h"
#include "nanite_webgpu/Completion.h"
#include "nanite_webgpu/PageStreaming.h"
#include "nanite_webgpu/MemoryBudget.h"
#include "nanite_webgpu/HardwarePacking.h"
#include "nanite_webgpu/HybridShaders.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>
#include <cstring>
void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
template<class F>void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"bad input accepted");}
void completion(){
 n::MemoryBudget budget(1024);auto resource=budget.TryReserve(512);std::weak_ptr<const void> weak=resource;
 n::SubmissionRetirement r;auto id=r.Retain(1,2,512,{resource});resource.reset();r.Pump();check(!weak.expired()&&r.ChargedBytes()==512,"encoding lease lost");
 rejects([&]{r.Submitted({2,2,id.serial});});n::SubmissionRetirement other;auto otherId=other.Retain(1,2,1,{std::make_shared<int>(1)});rejects([&]{other.Submitted(id);});other.AbandonAfterEncoderDiscard(otherId);auto signal=r.Submitted(id);rejects([&]{r.Submitted(id);});rejects([&]{r.AbandonAfterEncoderDiscard(id);});
 r.Close();r.Pump();check(!weak.expired(),"close fabricated completion");std::thread callback([=]{check(signal.Complete(true),"completion failed");check(!signal.Complete(false),"duplicate callback");});callback.join();
 check(!weak.expired(),"callback released owner resources");r.Pump();check(weak.expired()&&r.Empty()&&budget.Reserved()==0,"completed lease leak");rejects([&]{r.Submitted(id);});
 n::SubmissionRetirement failed;auto held=std::make_shared<int>(1);auto f=failed.Retain(1,9,1,{held});auto bad=failed.Submitted(f);bad.Complete(false);failed.Pump();check(failed.Faulted()&&!failed.Empty(),"failed completion recycled resources");failed.RetireDestroyedDevice(8);check(!failed.Empty(),"wrong device retired");failed.RetireDestroyedDevice(9);check(failed.Empty(),"destroyed device retained");
 n::SubmissionRetirement abandoned;auto a=abandoned.Retain(1,2,1,{held});abandoned.AbandonAfterEncoderDiscard(a);check(abandoned.Empty(),"abandoned encoder lease leak");
 check(!n::CompletionSignal{}.Complete(true),"invalid signal accepted");rejects([&]{abandoned.Retain(0,2,1,{held});});rejects([&]{abandoned.Retain(1,2,(64ull<<20)+1,{held});});
 auto all=budget.TryReserve(1024);check(all&&!budget.TryReserve(1),"budget overflow");all.reset();check(budget.Reserved()==0,"budget did not release");
}
void operations(){
 auto cooked=n::cpu::CookMesh(n::MeshView(grid()));check(bool(cooked),cooked.error.c_str());auto h=n::PackGpuHierarchy(*cooked.hierarchy);
 n::GraphicsLimits limits{1ull<<30,1ull<<30,8,4,256,256,65535};std::array<std::uint32_t,3> map{0,0,1};auto p=n::PlanGpuFrame(h,3,map,2,limits);
 n::SelectionView view;view.width=view.height=64;view.view.m[14]=-3;view.projection=n::math::Mat4::orthographic_center_rh_zo(1.5,1.5,.05,100);
 std::array<n::GpuSelectionInstance,3> input;for(auto& i:input)i=n::PackGpuInstance(n::math::Mat4::identity(),n::math::Mat4::identity(),view,{});
 unsigned writes=0,dispatches=0;std::uint64_t copied=0;n::GraphicsOperations ops;
 ops.write=[&](n::SelectionBuffer,std::span<const std::byte> b){++writes;copied+=b.size();};
 ops.dispatch=[&](n::SelectionStage stage,unsigned x,unsigned y){++dispatches;check(x&&y,"zero dispatch");if(stage==n::SelectionStage::ParallelEmit)check(x==3&&y==1,"parallel work shape");};
 n::EncodeSelection(p,h.capacity,input,map,true,ops);check(writes==3&&dispatches==3&&copied==p.instanceBytes+p.mappingBytes+16,"adapter operation/copy mismatch");
 const auto saved=writes;auto invalid=map;invalid[1]=2;rejects([&]{n::EncodeSelection(p,h.capacity,input,invalid,true,ops);});check(writes==saved,"invalid batch partially encoded");
 rejects([&]{n::EncodeSelection(p,h.capacity,input,map,false,{});});rejects([&]{n::PlanGpuFrame(h,3,map,2,limits,p.totalBytes-1);});rejects([&]{n::PlanGpuFrame(h,4097,map,2,limits);});
 // Record real adapter cost, no invented acceptance threshold or performance promotion.
 constexpr unsigned count=10000;writes=dispatches=0;copied=0;const auto started=std::chrono::steady_clock::now();for(unsigned i=0;i<count;++i)n::EncodeSelection(p,h.capacity,input,map,true,ops);
 const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();std::cout<<"ADAPTER iterations="<<count<<" ns_per_encode="<<double(ns)/count<<" copied_bytes_per_encode="<<copied/count<<" upload_allocations_per_encode=2 transient_bytes="<<p.totalBytes<<'\n';
 n::cpu::GeometryArtifact artifact;artifact.geometry=cooked.hierarchy;auto packed=n::PackHardwareGeometry(artifact,64ull<<20);check(packed.vertices.front().position[0]==-1&&packed.vertices.front().position[1]==-1,"implicit engine basis applied");auto basis=n::math::Mat4::identity();basis.m[0]=-1;auto mirrored=n::PackHardwareGeometry(artifact,64ull<<20,basis);check(mirrored.vertices.front().position[0]==1,"explicit consumer basis lost");
}
void streaming(){
 auto cooked=n::cpu::CookMesh(n::MeshView(grid()));check(bool(cooked),cooked.error.c_str());n::cpu::SourceInfo info;auto source=n::cpu::ReadPagedSource(n::cpu::SerializeArtifact(info,*cooked.hierarchy));auto archive=n::cpu::SerializePagedGeometry(*source);auto d=n::cpu::ReadPagedDirectory(std::span(archive).first(n::cpu::PagedHeaderBytes+cooked.hierarchy->clusters.size()*n::cpu::PageDirectoryEntryBytes),archive.size(),source);
 n::PageStreaming stream(d,1);stream.Roots();std::vector<bool> resident(d->Pages().size());n::PageUploadOperations ops;
 ops.ready=[] {return true;};ops.failed=[](unsigned){return false;};ops.resident=[&](unsigned id){return resident.at(id);};ops.evict=[&](unsigned id){if(d->Pages()[id].Pinned())return false;resident[id]=false;return true;};ops.stage=[&](auto page){resident[page->Id()]=true;return true;};
 check(!stream.CoarseReady(ops),"missing coarse coverage accepted");auto requests=stream.TakeReads(2);check(!requests.empty()&&requests.size()<=2,"bounded root requests");auto first=requests.front();auto decoded=[&](auto r){auto e=d->Pages()[r.page];return n::cpu::DecodedGeometryPage::Decode(d,r.page,std::span(archive).subspan(e.offset,e.compressedBytes));};
 n::PageStreaming foreign(d,1);foreign.Roots();auto foreignRequest=foreign.TakeReads(1).front();check(!stream.CompleteRead(foreignRequest,decoded(first)),"cross-registration result accepted");
 auto stale=first;++stale.sequence;check(!stream.CompleteRead(stale,decoded(first)),"stale request accepted");
 for(auto request:requests)check(stream.CompleteRead(request,decoded(request)),"current result rejected");check(!stream.CompleteRead(first,decoded(first)),"duplicate completion accepted");stream.Pump(ops,2);stream.Pump(ops,2);
 for(unsigned spin=0;!stream.CoarseReady(ops)&&spin<100;++spin){stream.Roots();for(auto r:stream.TakeReads(2))stream.CompleteRead(r,decoded(r));stream.Pump(ops,2);}check(stream.CoarseReady(ops),"coarse forest not published");
 rejects([&]{stream.TakeReads(3);});rejects([&]{const std::uint32_t invalid=UINT32_MAX;stream.Demand(std::span(&invalid,1));});
 auto fine=std::find_if(d->Pages().begin(),d->Pages().end(),[](auto e){return !e.Pinned();});check(fine!=d->Pages().end(),"fixture has no fine pages");auto id=fine->id;stream.Demand(std::span(&id,1));auto pending=stream.TakeReads(1);check(!pending.empty(),"fine demand absent");stream.Cancel();check(!stream.CompleteRead(pending[0],decoded(pending[0]))&&stream.TakeReads(2).empty(),"canceled source accepted late result");
 n::PageStreaming broken(d,2);broken.Roots();auto bad=broken.TakeReads(1);check(broken.FailRead(bad[0])&&broken.Failed(),"coarse integrity failure lost");
 rejects([&]{auto bytes=std::vector<std::byte>(std::span(archive).subspan(d->Pages()[0].offset,d->Pages()[0].compressedBytes).begin(),std::span(archive).subspan(d->Pages()[0].offset,d->Pages()[0].compressedBytes).end());bytes[0]^=std::byte{1};n::cpu::DecodedGeometryPage::Decode(d,0,bytes);});
}
int main(int argc,char** argv)try{check(argc==2,"mode required");std::string mode=argv[1];if(mode=="completion")completion();else if(mode=="operations")operations();else if(mode=="streaming")streaming();else throw std::invalid_argument("unknown mode");std::cout<<"PASS "<<mode<<'\n';return 0;}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
