#include "nanite_webgpu/GeometryArtifact.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace nanite_webgpu::cpu {
std::string GeometryProducerProfile(){
#ifdef _MSC_VER
    return "msvc-"+std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
    return "clang-" __clang_version__;
#else
    return "gcc-" __VERSION__;
#endif
}
namespace {
void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void serializationAdmission(const Mesh& mesh,const Settings& policy){
    const auto scratch=EstimateCookAdmission(mesh,policy);
    const auto raw=mesh.vertices.size()*std::uint64_t(sizeof(Vertex))+mesh.indices.size()*4ull+
        mesh.primitives.size()*std::uint64_t(sizeof(Primitive));
    // Sections, payload, output, canonical identity and validated rereads can
    // coexist. Bound their envelope before constructing any serialization copy.
    constexpr std::uint64_t ceiling=(512ull<<20)-(1ull<<20);
    check(scratch<=ceiling && raw<=(ceiling-scratch)/8,"artifact serialization working admission exceeded");
}
constexpr std::uint32_t constants[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
struct W {
    std::vector<std::byte> data;
    void u64(std::uint64_t v,unsigned n=8){for(unsigned i=0;i<n;++i)data.push_back(std::byte((v>>(i*8))&255));}
    void u32(std::uint32_t v){u64(v,4);}
    void f32(float v){u32(std::bit_cast<std::uint32_t>(v));}
    void f64(double v){u64(std::bit_cast<std::uint64_t>(v));}
    void bytes(std::span<const std::byte> s){data.insert(data.end(),s.begin(),s.end());}
    void digest(Digest d){for(auto x:d)data.push_back(std::byte(x));}
    void str(const std::string& s){check(s.size()<=4096,"artifact string budget");u32(std::uint32_t(s.size()));bytes(std::as_bytes(std::span(s.data(),s.size())));}
    template<class T>void ids(const std::vector<T>& v){check(v.size()<=UINT32_MAX,"artifact count overflow");u32(std::uint32_t(v.size()));for(auto x:v)u64(x,sizeof(T));}
    void bounds(Bounds b){for(double x:b.minimum)f64(x);for(double x:b.maximum)f64(x);}
};
struct AllocationBudget {
    std::uint64_t remaining;
    void consume(std::uint64_t bytes){check(bytes<=remaining,"artifact working allocation budget exceeded");remaining-=bytes;}
};
struct R {
    std::span<const std::byte> data;std::size_t pos=0;AllocationBudget* memory=nullptr;
    void allocation(std::uint64_t bytes){if(memory)memory->consume(bytes);}
    auto bytes(std::size_t n){check(n<=data.size()-pos,"truncated artifact");auto r=data.subspan(pos,n);pos+=n;return r;}
    std::uint64_t u64(unsigned n=8){std::uint64_t v=0;auto s=bytes(n);for(unsigned i=0;i<n;++i)v|=std::uint64_t(std::to_integer<unsigned>(s[i]))<<(8*i);return v;}
    std::uint32_t u32(){return std::uint32_t(u64(4));}
    float f32(){return std::bit_cast<float>(u32());}
    double f64(){return std::bit_cast<double>(u64());}
    std::size_t count(std::size_t minimum,std::size_t cap){auto n=u32();check(n<=cap && n<=(data.size()-pos)/minimum,"artifact count/allocation budget");return n;}
    Digest digest(){Digest d;for(auto& x:d)x=std::uint8_t(u64(1));return d;}
    std::string str(){auto n=count(1,4096);auto s=bytes(n);allocation(n+1);return {reinterpret_cast<const char*>(s.data()),s.size()};}
    template<class T>std::vector<T> ids(std::size_t cap){auto n=count(sizeof(T),cap);allocation(n*sizeof(T));std::vector<T> r;r.reserve(n);for(std::size_t i=0;i<n;++i)r.push_back(T(u64(sizeof(T))));return r;}
    Bounds bounds(){Bounds b;for(auto& x:b.minimum)x=f64();for(auto& x:b.maximum)x=f64();return b;}
    void end(){check(pos==data.size(),"unexpected trailing section data");}
};
void settings(W& w,const Settings& s){for(auto n:{s.maxVertices,s.maxTriangles,s.targetGroupSize,s.maxLevels})w.u32(n);w.f32(s.absoluteError==0?0.f:s.absoluteError);
    w.u64(s.maxInputBytes);w.u64(s.maxWorkingBytes);w.u32(s.maxVerticesTotal);w.u32(s.maxIndicesTotal);w.u32(s.maxGlobalTriangles);w.u64(s.globalWorkBudget);w.u64(s.candidateWorkBudget);}
Settings settings(R& r){Settings s;s.maxVertices=r.u32();s.maxTriangles=r.u32();s.targetGroupSize=r.u32();s.maxLevels=r.u32();s.absoluteError=r.f32();s.maxInputBytes=r.u64();s.maxWorkingBytes=r.u64();s.maxVerticesTotal=r.u32();s.maxIndicesTotal=r.u32();s.maxGlobalTriangles=r.u32();s.globalWorkBudget=r.u64();s.candidateWorkBudget=r.u64();
    check(s.maxInputBytes<=(128ull<<20) && s.maxWorkingBytes<=(512ull<<20) && s.maxVerticesTotal<=1000000 && s.maxIndicesTotal<=3000000 && s.maxGlobalTriangles<=262144 &&
        s.globalWorkBudget<=100000000 && s.candidateWorkBudget<=100000000,"unsupported artifact resource policy");return s;}
void source(W& w,const SourceInfo& i){w.str(i.key);w.str(i.importSettings);w.str(i.producer);w.digest(i.content);w.u32(i.mesh);w.u32(i.node);w.u32(i.materialCount);for(auto x:i.nodeTransform)w.f32(x);w.str(MeshoptimizerRevision);w.str(AlgorithmProfile);}
SourceInfo source(R& r){SourceInfo i;i.key=r.str();i.importSettings=r.str();i.producer=r.str();i.content=r.digest();i.mesh=r.u32();i.node=r.u32();i.materialCount=r.u32();for(auto& x:i.nodeTransform)x=r.f32();
    check(r.str()==MeshoptimizerRevision && r.str()==AlgorithmProfile,"cooker dependency/profile mismatch");return i;}
void fallback(W& w,const Mesh& m){w.str(m.name);w.u32((m.hasMorphTargets?1u:0u)|(m.hasSkinAttributes?2u:0u));w.u32(std::uint32_t(m.vertices.size()));
    for(const auto& v:m.vertices){for(auto x:{v.position.x,v.position.y,v.position.z,v.normal.x,v.normal.y,v.normal.z,v.uv.x,v.uv.y,v.uv1.x,v.uv1.y,v.tangent.x,v.tangent.y,v.tangent.z,v.tangent.w})w.f32(x);
        w.u32((v.hasTexCoord1?1u:0u)|(v.hasTangent?2u:0u));for(auto x:v.joints)w.u32(x);for(auto x:v.weights)w.f32(x);}
    w.ids(m.indices);w.u32(std::uint32_t(m.primitives.size()));for(auto p:m.primitives){w.u32(p.firstIndex);w.u32(p.indexCount);w.u32(std::bit_cast<std::uint32_t>(p.materialIndex));}}
Mesh fallback(R& r,const Settings& s){Mesh m;m.name=r.str();auto flags=r.u32();check(flags<=3,"invalid deformation flags");m.hasMorphTargets=flags&1;m.hasSkinAttributes=flags&2;auto n=r.count(124,s.maxVerticesTotal);check(n<=s.maxInputBytes/sizeof(Vertex),"fallback allocation budget");r.allocation(n*sizeof(Vertex));m.vertices.resize(n);
    for(auto& v:m.vertices){float* fields[]={&v.position.x,&v.position.y,&v.position.z,&v.normal.x,&v.normal.y,&v.normal.z,&v.uv.x,&v.uv.y,&v.uv1.x,&v.uv1.y,&v.tangent.x,&v.tangent.y,&v.tangent.z,&v.tangent.w};for(auto p:fields)*p=r.f32();
        auto flags=r.u32();check(flags<=3,"invalid vertex attribute flags");v.hasTexCoord1=flags&1;v.hasTangent=flags&2;for(auto& x:v.joints)x=r.u32();for(auto& x:v.weights)x=r.f32();}
    m.indices=r.ids<std::uint32_t>(s.maxIndicesTotal);n=r.count(12,65536);r.allocation(n*sizeof(Primitive));m.primitives.resize(n);for(auto& p:m.primitives){p.firstIndex=r.u32();p.indexCount=r.u32();p.materialIndex=std::bit_cast<std::int32_t>(r.u32());}return m;}
void sourceValid(const SourceInfo& i,const Hierarchy& h){check(!i.key.empty() && i.key.size()<=4096 && i.key.front()!='/' && i.key.find(':')==std::string::npos,"source identity must be logical/project-relative");
    check(i.mesh<1000000 && i.node<1000000 && i.materialCount<=65536,"source identity/material budget exceeded");
    for(float x:i.nodeTransform)check(std::isfinite(x),"invalid node transform");
    const auto& m=i.nodeTransform;
    const double determinant=double(m[0])*(double(m[5])*m[10]-double(m[9])*m[6])-double(m[4])*(double(m[1])*m[10]-double(m[9])*m[2])+double(m[8])*(double(m[1])*m[6]-double(m[5])*m[2]);
    check(m[3]==0 && m[7]==0 && m[11]==0 && m[15]==1 && std::isfinite(determinant) && determinant!=0,"unsupported artifact node transform");
    for(auto p:h.fallback.primitives)check(p.materialIndex==-1 || (p.materialIndex>=0 && std::uint32_t(p.materialIndex)<i.materialCount),"artifact material identity out of range");}
}
Digest Sha256(std::span<const std::byte> input){check(input.size()<=UINT64_MAX/8-128,"hash input size overflow");std::uint32_t h[]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto count=(input.size()+9+63)/64;for(std::size_t block=0;block<count;++block){std::uint32_t w[64]{};
        for(unsigned j=0;j<64;++j){auto index=block*64+j;unsigned b=index<input.size()?std::to_integer<unsigned>(input[index]):index==input.size()?128u:0u;
            if(index>=count*64-8)b=unsigned((std::uint64_t(input.size())*8)>>(8*(count*64-1-index)))&255u;w[j/4]|=b<<(24-8*(j%4));}
        for(unsigned j=16;j<64;++j){auto x=w[j-15],y=w[j-2];w[j]=w[j-16]+(std::rotr(x,7)^std::rotr(x,18)^(x>>3))+w[j-7]+(std::rotr(y,17)^std::rotr(y,19)^(y>>10));}
        auto a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],v=h[7];
        for(unsigned j=0;j<64;++j){auto t1=v+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+constants[j]+w[j];auto t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));v=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
        const std::uint32_t state[]={a,b,c,d,e,f,g,v};for(unsigned j=0;j<8;++j)h[j]+=state[j];}
    Digest digest;for(unsigned j=0;j<32;++j)digest[j]=std::uint8_t(h[j/4]>>(24-8*(j%4)));return digest;}
std::string Hex(Digest digest){constexpr char digits[]="0123456789abcdef";std::string s;for(auto x:digest){s+=digits[x>>4];s+=digits[x&15];}return s;}
Digest CacheIdentity(const SourceInfo& i,const Mesh& m,const Settings& s){serializationAdmission(m,s);W w;w.u32(ArtifactFormatVersion);w.u32(CookerVersion);w.u32(ArtifactLayoutVersion);source(w,i);settings(w,s);fallback(w,m);return Sha256(w.data);}
std::vector<std::byte> SerializeArtifact(const SourceInfo& i,const Hierarchy& h){serializationAdmission(h.fallback,h.settings);ValidateHierarchy(h);sourceValid(i,h);
    std::array<W,4> sections;source(sections[0],i);settings(sections[0],h.settings);fallback(sections[1],h.fallback);
    auto& c=sections[2];c.u32(std::uint32_t(h.clusters.size()));for(const auto& x:h.clusters){c.u32(x.primitive);c.ids(x.vertices);c.ids(x.triangles);c.bounds(x.bounds);}
    auto& b=sections[3];b.u32(std::uint32_t(h.bundles.size()));for(const auto& x:h.bundles){b.u32(x.primitive);b.u32(x.level);b.ids(x.clusters);b.ids(x.children);b.bounds(x.bounds);b.f64(x.positionalBound);b.f32(x.simplifierMetric);}b.ids(h.roots);b.u32(h.stalledGroups);b.u32(h.rejectedGroups);
    W payload;for(auto& s:sections)payload.bytes(s.data);check(payload.data.size()<=(256ull<<20)-200,"artifact byte budget exceeded");
    W out;for(char x:std::string("DWVGCPU1"))out.u64(std::uint8_t(x),1);for(auto n:{ArtifactFormatVersion,CookerVersion,ArtifactLayoutVersion,0x01020304u})out.u32(n);
    out.u64(200+payload.data.size());out.u32(4);out.u32(0);out.digest(CacheIdentity(i,h.fallback,h.settings));out.digest(Sha256(payload.data));
    std::uint64_t offset=200;for(unsigned n=0;n<4;++n){out.u32(n+1);out.u32(0);out.u64(offset);out.u64(sections[n].data.size());offset+=sections[n].data.size();}
    out.bytes(payload.data);return out.data;}
GeometryArtifact ReadArtifact(std::span<const std::byte> bytes,std::uint64_t budget,std::uint64_t workingBudget){check(bytes.size()>=200 && bytes.size()<=budget && bytes.size()<=(256ull<<20),"artifact file allocation budget");R r{bytes};
    check(std::string(reinterpret_cast<const char*>(r.bytes(8).data()),8)=="DWVGCPU1","wrong artifact magic");check(r.u32()==ArtifactFormatVersion && r.u32()==CookerVersion && r.u32()==ArtifactLayoutVersion,"unsupported artifact version/layout");check(r.u32()==0x01020304,"wrong artifact endianness");
    check(r.u64()==bytes.size() && r.u32()==4 && r.u32()==0,"invalid artifact header");auto key=r.digest(),integrity=r.digest();
    std::array<std::span<const std::byte>,4> section;std::uint64_t next=200;
    for(unsigned n=0;n<4;++n){check(r.u32()==n+1 && r.u32()==0,"missing/invalid section");auto offset=r.u64(),length=r.u64();
        check(offset==next && offset<=bytes.size() && length<=bytes.size()-offset,"invalid section range");section[n]=bytes.subspan(std::size_t(offset),std::size_t(length));next+=length;}
    check(next==bytes.size() && Sha256(bytes.subspan(200))==integrity,"artifact checksum or length mismatch");
    R meta{section[0]};auto info=source(meta);auto policy=settings(meta);meta.end();
    AllocationBudget allocations{std::min(workingBudget,std::min<std::uint64_t>(policy.maxWorkingBytes,512ull<<20))};
    allocations.consume(sizeof(Hierarchy)+64+info.key.size()+info.importSettings.size()+info.producer.size());
    auto h=std::make_shared<Hierarchy>();h->settings=policy;
    R input{section[1],0,&allocations};h->fallback=fallback(input,h->settings);input.end();
    // Reserve a conservative validation/canonical-hashing working estimate
    // before admitting the hierarchy arrays, not after trusting their counts.
    allocations.consume(EstimateCookAdmission(h->fallback,h->settings));
    R clusters{section[2],0,&allocations};auto count=clusters.count(12,h->settings.maxGlobalTriangles);allocations.consume(count*sizeof(Cluster));h->clusters.reserve(count);for(std::size_t n=0;n<count;++n){Cluster c;c.primitive=clusters.u32();c.vertices=clusters.ids<std::uint32_t>(255);c.triangles=clusters.ids<std::uint8_t>(1536);c.bounds=clusters.bounds();h->clusters.push_back(std::move(c));}clusters.end();
    R bundles{section[3],0,&allocations};count=bundles.count(28,h->settings.maxGlobalTriangles);allocations.consume(count*sizeof(Bundle));h->bundles.reserve(count);for(std::size_t n=0;n<count;++n){Bundle b;b.primitive=bundles.u32();b.level=bundles.u32();b.clusters=bundles.ids<std::uint32_t>(h->settings.maxGlobalTriangles);b.children=bundles.ids<std::uint32_t>(12);b.bounds=bundles.bounds();b.positionalBound=bundles.f64();b.simplifierMetric=bundles.f32();h->bundles.push_back(std::move(b));}h->roots=bundles.ids<std::uint32_t>(h->settings.maxGlobalTriangles);h->stalledGroups=bundles.u32();h->rejectedGroups=bundles.u32();bundles.end();
    sourceValid(info,*h);check(CacheIdentity(info,h->fallback,h->settings)==key,"artifact source/settings identity mismatch");ValidateHierarchy(*h);
    return {std::move(info),std::move(h),key,bytes.size(),section[1].size()};}
}
