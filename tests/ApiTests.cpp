#include "nanite_webgpu/GeometryArtifact.h"
#include <atomic>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace nanite_webgpu;
using namespace nanite_webgpu::cpu;
void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
Mesh grid(){
 Mesh m;m.name="procedural";const unsigned n=12;
 for(unsigned y=0;y<=n;++y)for(unsigned x=0;x<=n;++x){Vertex v;v.position={float(x),float(y),float(x*x+y*y)/256};v.normal={0,0,1};v.uv={float(x)/n,float(y)/n};m.vertices.push_back(v);}
 for(unsigned y=0;y<n;++y)for(unsigned x=0;x<n;++x){auto a=y*(n+1)+x;m.indices.insert(m.indices.end(),{a,a+1,a+n+2,a,a+n+2,a+n+1});}
 m.primitives={{0,std::uint32_t(m.indices.size()/2),7},{std::uint32_t(m.indices.size()/2),std::uint32_t(m.indices.size()/2),2}};return m;
}
int main()try{
 auto input=grid();MeshView view(input);auto result=CookMesh(view);check(bool(result),result.error.c_str());
 SourceInfo source;const auto bytes=SerializeArtifact(source,*result.hierarchy);
 check(bytes==SerializeArtifact(source,*CookMesh(input).hierarchy),"owned/view deterministic parity");
 auto stored=result.hierarchy->fallback.vertices.front().position.x;input.vertices[0].position.x=123;
 check(result.hierarchy->fallback.vertices.front().position.x==stored,"result borrows caller vertex data");
 auto m=grid();Settings limits;limits.maxWorkingBytes=1;check(!CookMesh(m,limits),"working admission ignored");
 limits={};limits.maxInputBytes=1;check(!CookMesh(m,limits),"input admission ignored");
 limits={};limits.maxVerticesTotal=2;check(!CookMesh(m,limits),"count admission ignored");
 m.indices[0]=UINT32_MAX;check(!CookMesh(m),"invalid index accepted");m=grid();m.vertices[0].position.x=std::numeric_limits<float>::infinity();check(!CookMesh(m),"nonfinite accepted");
 m=grid();m.primitives[0].firstIndex=1;check(!CookMesh(m),"incomplete material range accepted");
 m=grid();m.hasSkinAttributes=true;check(!CookMesh(m),"deforming mesh accepted");
 CancellationSource canceled;canceled.Cancel();check(!CookMesh(grid(),{},canceled.Token()),"pre-cancel ignored");
 struct Poll {mutable unsigned calls=0;};Poll poll;
 auto token=CancellationToken(&poll,[](const void* p)noexcept{return ++static_cast<const Poll*>(p)->calls>=3;});
 auto interrupted=CookMesh(grid(),{},token);check(!interrupted && interrupted.error.find("canceled")!=std::string::npos && poll.calls>=3,"cooperative mid-operation cancel ignored");
 // Calls share only private immutable code and dependency allocator registration; budget accounting is per thread.
 auto a=std::async(std::launch::async,[]{return CookMesh(grid());});auto b=std::async(std::launch::async,[]{return CookMesh(grid());});
 auto ra=a.get(),rb=b.get();check(bool(ra)&&bool(rb),"parallel independent cook failed");
 check(SerializeArtifact(source,*ra.hierarchy)==SerializeArtifact(source,*rb.hierarchy),"parallel output differs");
 check(ra.measurements.thirdPartyPeakBytes>0 && ra.measurements.plannedWorkingBytes<=ra.hierarchy->settings.maxWorkingBytes,"budget evidence absent");
 std::cout<<"PASS neutral views, owned results, deterministic concurrent cooks, admission, errors and cancellation\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
