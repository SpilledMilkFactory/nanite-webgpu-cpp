#include "nanite_webgpu/GeometryPages.h"
#include "MeshoptimizerPrivate.h"
#include <meshoptimizer.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace nanite_webgpu;
using namespace nanite_webgpu::cpu;
namespace {
void check(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F>void reject(F f,const char* why){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,why);}
void word(std::vector<std::byte>& bytes,std::size_t at,std::uint64_t value,unsigned count=4) {
    for(unsigned i=0;i<count;++i)bytes.at(at+i)=std::byte(value>>(8*i));
}
std::uint32_t word(const std::vector<std::byte>& bytes,std::size_t at) {
    std::uint32_t v=0;for(unsigned i=0;i<4;++i)v|=std::uint32_t(std::to_integer<unsigned>(bytes.at(at+i)))<<(8*i);return v;
}
void digest(std::vector<std::byte>& bytes,std::size_t at,const Digest& d){std::memcpy(bytes.data()+at,d.data(),32);}
void seal(std::vector<std::byte>& prefix){digest(prefix,112,Sha256(std::span(prefix).subspan(PagedHeaderBytes)));}
Mesh fixture(bool split) {
    Mesh mesh;constexpr unsigned n=16;
    for(unsigned y=0;y<=n;++y)for(unsigned x=0;x<=n;++x) {
        Vertex v;v.position={float(x)/n,float(y)/n,float(x*x+y*y)/1024};
        v.normal={0,0,1};v.uv={float(x)/n,float(y)/n};v.uv1={float(y)/n,float(x)/n};
        v.tangent={1,0,0,(x%2)?-1.f:1.f};v.hasTangent=v.hasTexCoord1=true;mesh.vertices.push_back(v);
    }
    for(unsigned y=0;y<n;++y)for(unsigned x=0;x<n;++x) {
        const auto a=y*(n+1)+x;mesh.indices.insert(mesh.indices.end(),{a,a+1,a+n+2,a,a+n+2,a+n+1});
    }
    if(split)for(unsigned p=0;p<4;++p)mesh.primitives.push_back({p*384,384,std::array<int,4>{7,2,7,-1}[p]});
    else mesh.primitives.push_back({0,std::uint32_t(mesh.indices.size()),7});
    return mesh;
}
}
int main()try {
    std::uint64_t totalCompressed=0,totalRaw=0,totalMetadata=0;double decodeMs=0,convertMs=0;
    for(bool split:{false,true}) {
        const auto cooked=CookMesh(fixture(split));check(bool(cooked),cooked.error.c_str());
        SourceInfo info;info.nodeTransform[0]=-2;info.nodeTransform[5]=.5f;info.nodeTransform[4]=.25f;
        const auto artifact=SerializeArtifact(info,*cooked.hierarchy);const auto source=ReadPagedSource(artifact);
        const auto begin=std::chrono::steady_clock::now();const auto archive=SerializePagedGeometry(*source);
        convertMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        const auto prefixBytes=PagedHeaderBytes+cooked.hierarchy->clusters.size()*PageDirectoryEntryBytes;
        std::vector<std::byte> prefix(archive.begin(),archive.begin()+prefixBytes);
        const auto directory=ReadPagedDirectory(prefix,archive.size(),source);
        check(directory->Pages().size()==cooked.hierarchy->clusters.size(),"page count");
        check(directory->PinnedBytes()>0 && directory->PinnedBytes()<directory->DecodedBytes(),"nontrivial coarse coverage");
        check(source->Artifact().source.nodeTransform==info.nodeTransform,"transform identity changed");
        std::vector<std::uint32_t> rootCut;
        for(auto r:source->Artifact().geometry->roots) {
            rootCut.push_back(r);for(auto c:source->Artifact().geometry->bundles[r].clusters)check(directory->Pages()[c].Pinned(),"coarse root page unpinned");
        }
        ValidateCut(*source->Artifact().geometry,rootCut);
        std::vector<std::uint32_t> desired;
        for(std::uint32_t b=0;b<cooked.hierarchy->bundles.size();++b)if(cooked.hierarchy->bundles[b].children.empty())desired.push_back(b);
        std::vector<std::uint8_t> resident(directory->Pages().size());
        for(const auto& e:directory->Pages())resident[e.id]=e.Pinned();
        auto cut=ReferenceResidentCut(*directory,desired,resident);
        check(cut.residencyLimited && cut.bundles==rootCut && !cut.missingPages.empty(),"missing children did not retain complete roots");
        // Arriving pages are considered individually. Every intermediate result
        // must remain a legal cut; the last dependency enables atomic refinement.
        std::size_t transitions=0;
        while(cut.residencyLimited) {
            check(++transitions<=directory->Pages().size(),"stable feasible requests made no progress");
            const auto request=cut.missingPages.front();resident[request]=1;
            cut=ReferenceResidentCut(*directory,desired,resident);ValidateCut(*cooked.hierarchy,cut.bundles);
        }
        auto actual=cut.bundles;std::sort(actual.begin(),actual.end());check(actual==desired,"all-ready finest cut mismatch");
        // Eviction degrades to resident parents; reloading restores a complete cut.
        const auto finePage=cooked.hierarchy->bundles[desired.front()].clusters.front();resident[finePage]=0;
        cut=ReferenceResidentCut(*directory,desired,resident);check(cut.residencyLimited,"fine eviction not reflected by oracle");
        resident[finePage]=1;check(!ReferenceResidentCut(*directory,desired,resident).residencyLimited,"reloaded fine page not usable");
        const auto coarse=std::find_if(directory->Pages().begin(),directory->Pages().end(),[](const auto& e){return e.Pinned();});
        resident[coarse->id]=0;reject([&]{ReferenceResidentCut(*directory,desired,resident);},"missing mandatory root admitted");
        // Read independently, in reverse order. No preceding compression streams.
        for(std::size_t p=directory->Pages().size();p--;) {
            const auto& e=directory->Pages()[p];const auto payload=std::span(archive).subspan(e.offset,e.compressedBytes);
            const auto start=std::chrono::steady_clock::now();const auto raw=DecodeGeometryPage(*directory,p,payload);
            decodeMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            check(raw.size()==e.decodedBytes,"lossless decoded length");totalCompressed+=e.compressedBytes;totalRaw+=e.decodedBytes;
            const auto& c=source->Artifact().geometry->clusters[p];
            for(std::size_t v=0;v<c.vertices.size();++v) {
                const auto& original=source->Artifact().geometry->fallback.vertices[c.vertices[v]];
                // Shared boundary source IDs and both UVs/handedness survive bit-exact.
                check(word(raw,v*128)==c.vertices[v],"shared boundary identity changed");
                check(word(raw,v*128+36)==std::bit_cast<std::uint32_t>(original.uv1.x),"UV1 seam changed");
                check(word(raw,v*128+56)==std::bit_cast<std::uint32_t>(original.tangent.w),"handedness changed");
            }
            reject([&]{DecodeGeometryPage(*directory,p,payload,e.decodedBytes-1);},"decode admission ignored");
            auto bad=std::vector<std::byte>(payload.begin(),payload.end());bad.back()^=std::byte{1};
            reject([&]{DecodeGeometryPage(*directory,p,bad);},"payload corruption accepted");
            reject([&]{DecodeGeometryPage(*directory,p,payload.first(payload.size()-1));},"truncated page accepted");
        }
        totalMetadata+=prefix.size();
        check(SerializePagedGeometry(*source)==archive,"page conversion nondeterministic");
        for(unsigned mode=0;mode<16;++mode) {
            auto bad=prefix;const auto e=PagedHeaderBytes;
            switch(mode) {
            case 0:bad[0]^=std::byte{1};break;
            case 1:word(bad,8,2);break;
            case 2:word(bad,12,2);break;
            case 3:word(bad,20,99);break;
            case 4:word(bad,40,UINT32_MAX);break;
            case 5:bad[80]^=std::byte{1};break;
            case 6:word(bad,e,1);break;
            case 7:word(bad,e+4,UINT32_MAX);break;
            case 8:word(bad,e+8,UINT32_MAX);break;
            case 9:word(bad,e+12,2);break;
            case 10:word(bad,e+16,UINT32_MAX);break;
            case 11:word(bad,e+24,UINT64_MAX,8);break;
            case 12:word(bad,e+32,UINT32_MAX);break;
            case 13:word(bad,e+36,UINT32_MAX);break;
            case 14:word(bad,e+40,UINT32_MAX);break;
            case 15:word(bad,e+PageDirectoryEntryBytes+24,directory->Pages()[0].offset,8);break;
            }
            seal(bad);reject([&]{ReadPagedDirectory(bad,archive.size(),source);},"rehashed invalid metadata accepted");
        }
        // A forged but valid compressed vertex stream and recomputed hashes must
        // still fail the semantic comparison to the independently validated source.
        const auto& e=directory->Pages()[0];auto raw=DecodeGeometryPage(*directory,0,std::span(archive).subspan(e.offset,e.compressedBytes));
        raw[4]^=std::byte{1};
        std::vector<unsigned char> encoded(meshopt_encodeVertexBufferBound(e.vertices,PageVertexStride));
        const auto bytes=meshopt_encodeVertexBufferLevel(encoded.data(),encoded.size(),raw.data(),e.vertices,PageVertexStride,2,1);
        check(bytes!=0,"semantic mutation encoder failed");
        std::vector<std::byte> forgedPage(bytes+e.indexBytes);
        std::memcpy(forgedPage.data(),encoded.data(),bytes);
        std::memcpy(forgedPage.data()+bytes,archive.data()+e.offset+e.vertexBytes,e.indexBytes);
        forgedPage.resize((forgedPage.size()+3)&~std::size_t(3),std::byte{});
        const auto newTotal=archive.size()-e.compressedBytes+forgedPage.size();auto badPrefix=prefix;
        word(badPrefix,32,newTotal,8);word(badPrefix,PagedHeaderBytes+32,forgedPage.size());word(badPrefix,PagedHeaderBytes+40,bytes);
        for(std::size_t p=1;p<directory->Pages().size();++p)
            word(badPrefix,PagedHeaderBytes+p*PageDirectoryEntryBytes+24,directory->Pages()[p].offset-e.compressedBytes+forgedPage.size(),8);
        digest(badPrefix,PagedHeaderBytes+48,Sha256(forgedPage));
        digest(badPrefix,PagedHeaderBytes+80,Sha256(raw));seal(badPrefix);
        const auto forged=ReadPagedDirectory(badPrefix,newTotal,source);
        reject([&]{DecodeGeometryPage(*forged,0,forgedPage);},"rehashed semantic corruption accepted");
        reject([&]{ReadPagedDirectory(prefix,archive.size()+1,source);},"trailing archive bytes accepted");
        reject([&]{ReadPagedDirectory(std::span(prefix).first(prefix.size()-1),archive.size(),source);},"truncated directory accepted");
        reject([&]{DecodeGeometryPage(*directory,UINT32_MAX,{});},"unknown page accepted");
        auto badArtifact=artifact;badArtifact.back()^=std::byte{1};
        reject([&]{ReadPagedSource(badArtifact);},"corrupt companion artifact accepted");
    }
    std::cout<<"{\"schema_version\":1,\"status\":\"CPU_PAGE_FOUNDATION_PASS\",\"compressed_payload_bytes\":"<<totalCompressed
        <<",\"decoded_payload_bytes\":"<<totalRaw<<",\"directory_bytes\":"<<totalMetadata
        <<",\"payload_ratio\":"<<double(totalCompressed)/totalRaw<<",\"conversion_ms\":"<<convertMs
        <<",\"decode_and_semantic_check_ms\":"<<decodeMs<<",\"gpu_streaming_executed\":false}\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
