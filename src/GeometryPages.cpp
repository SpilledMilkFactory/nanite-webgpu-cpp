#include "nanite_webgpu/GeometryPages.h"
#include <meshoptimizer.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace nanite_webgpu::cpu {
namespace {
void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
struct Writer {
    std::vector<std::byte> data;
    void word(std::uint64_t v,unsigned bytes=4){for(unsigned i=0;i<bytes;++i)data.push_back(std::byte(v>>(i*8)));}
    void append(std::span<const std::byte> s){data.insert(data.end(),s.begin(),s.end());}
    void digest(const Digest& d){append(std::as_bytes(std::span(d)));}
    void scalar(float f){word(std::bit_cast<std::uint32_t>(f));}
};
struct Reader {
    std::span<const std::byte> data;std::size_t at=0;
    std::uint64_t word(unsigned bytes=4){check(bytes<=data.size()-at,"truncated page metadata");std::uint64_t v=0;
        for(unsigned i=0;i<bytes;++i)v|=std::uint64_t(std::to_integer<unsigned>(data[at++]))<<(8*i);return v;}
    Digest digest(){Digest d{};for(auto& b:d)b=std::uint8_t(word(1));return d;}
};
std::uint64_t aligned(std::uint64_t n){check(n<=PagedArchiveByteLimit-3,"page alignment overflow");return (n+3)&~std::uint64_t(3);}
struct Ownership {std::vector<std::uint32_t> bundles;std::vector<bool> pinned;};
Ownership ownership(const Hierarchy& h) {
    Ownership o;o.bundles.assign(h.clusters.size(),UINT32_MAX);o.pinned.resize(h.clusters.size());
    for(std::uint32_t b=0;b<h.bundles.size();++b)for(auto c:h.bundles[b].clusters) {
        check(c<o.bundles.size() && o.bundles[c]==UINT32_MAX,"page cluster ownership invalid");o.bundles[c]=b;
    }
    for(auto b:h.roots){check(b<h.bundles.size(),"page root out of range");for(auto c:h.bundles[b].clusters)o.pinned[c]=true;}
    for(auto b:o.bundles)check(b!=UINT32_MAX,"unowned page cluster");return o;
}
std::vector<std::byte> canonical(const Hierarchy& h,std::uint32_t id) {
    check(id<h.clusters.size(),"invalid logical page ID");const auto& c=h.clusters[id];
    const auto bytes=c.vertices.size()*std::uint64_t(PageVertexStride)+c.triangles.size()*4ull;
    check(bytes && bytes<=PageByteLimit && c.vertices.size()<=255 && c.triangles.size()<=1536,"page decoded limit");
    Writer w;w.data.reserve(bytes);
    for(auto index:c.vertices) {
        check(index<h.fallback.vertices.size(),"page source vertex reference");w.word(index);const auto& v=h.fallback.vertices[index];
        for(float f:{v.position.x,v.position.y,v.position.z,v.normal.x,v.normal.y,v.normal.z,v.uv.x,v.uv.y,
            v.uv1.x,v.uv1.y,v.tangent.x,v.tangent.y,v.tangent.z,v.tangent.w})w.scalar(f);
        w.word((v.hasTexCoord1?1u:0u)|(v.hasTangent?2u:0u));
        for(auto j:v.joints)w.word(j);for(float f:v.weights)w.scalar(f);
    }
    for(auto index:c.triangles){check(index<c.vertices.size(),"page local index reference");w.word(index);}
    check(w.data.size()==bytes,"page canonical stride");return std::move(w.data);
}
void entry(Writer& w,const PageEntry& e) {
    for(auto v:{e.id,e.bundle,e.primitive,e.flags,e.vertices,e.indices})w.word(v);
    w.word(e.offset,8);for(auto v:{e.compressedBytes,e.decodedBytes,e.vertexBytes,e.indexBytes})w.word(v);
    w.digest(e.compressedDigest);w.digest(e.decodedDigest);
}
PageEntry entry(Reader& r) {
    PageEntry e;e.id=r.word();e.bundle=r.word();e.primitive=r.word();e.flags=r.word();e.vertices=r.word();e.indices=r.word();
    e.offset=r.word(8);e.compressedBytes=r.word();e.decodedBytes=r.word();e.vertexBytes=r.word();e.indexBytes=r.word();
    e.compressedDigest=r.digest();e.decodedDigest=r.digest();return e;
}
}

std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte> bytes) {
    return ReadPagedSource(bytes,256ull<<20,512ull<<20);
}
std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte> bytes,std::uint64_t fileBudget,std::uint64_t workingBudget) {
    auto p=std::shared_ptr<PagedSource>(new PagedSource);
    p->artifact=ReadArtifact(bytes,fileBudget,workingBudget);p->digest=Sha256(bytes);return p;
}

std::vector<std::byte> SerializePagedGeometry(const PagedSource& source) {
    const auto& h=*source.Artifact().geometry;const auto owners=ownership(h);
    check(!h.clusters.empty() && h.clusters.size()<=262144,"page directory count");
    // Reserve bounded aggregate encoding space before keeping payload copies. The
    // immutable artifact/its validation admission is separate and remains charged.
    const auto prefix=PagedHeaderBytes+h.clusters.size()*std::uint64_t(PageDirectoryEntryBytes);
    check(prefix<PagedArchiveByteLimit,"page directory byte limit");
    std::vector<PageEntry> entries;entries.reserve(h.clusters.size());Writer payload;
    std::uint64_t estimate=prefix;
    for(std::uint32_t id=0;id<h.clusters.size();++id) {
        const auto& c=h.clusters[id];const auto vb=meshopt_encodeVertexBufferBound(c.vertices.size(),PageVertexStride);
        const auto ib=meshopt_encodeIndexSequenceBound(c.triangles.size(),c.vertices.size());
        check(vb<=PageByteLimit && ib<=PageByteLimit && vb+ib+3<=PageByteLimit,"page codec scratch limit");
        check(vb+ib+3<=(PagedArchiveByteLimit-estimate)/2,"page conversion aggregate admission");estimate+=2*(vb+ib+3);
    }
    for(std::uint32_t id=0;id<h.clusters.size();++id) {
        const auto raw=canonical(h,id);const auto& c=h.clusters[id];
        std::vector<unsigned char> vertices(meshopt_encodeVertexBufferBound(c.vertices.size(),PageVertexStride));
        const auto vbytes=meshopt_encodeVertexBufferLevel(vertices.data(),vertices.size(),raw.data(),c.vertices.size(),PageVertexStride,2,1);
        check(vbytes!=0,"vertex page compression failed");vertices.resize(vbytes);
        std::vector<unsigned int> indices(c.triangles.begin(),c.triangles.end());
        std::vector<unsigned char> encoded(meshopt_encodeIndexSequenceBound(indices.size(),c.vertices.size()));
        const auto ibytes=meshopt_encodeIndexSequence(encoded.data(),encoded.size(),indices.data(),indices.size());
        check(ibytes!=0,"index page compression failed");encoded.resize(ibytes);
        check(meshopt_decodeVertexVersion(vertices.data(),vertices.size())==1 &&
            meshopt_decodeIndexVersion(encoded.data(),encoded.size())==1,"page encoder profile was changed globally");
        Writer page;page.append(std::as_bytes(std::span(vertices)));page.append(std::as_bytes(std::span(encoded)));
        page.data.resize(aligned(page.data.size()),std::byte{});
        check(page.data.size()<=PageByteLimit,"compressed page size limit");
        PageEntry e;e.id=id;e.bundle=owners.bundles[id];e.primitive=c.primitive;e.flags=owners.pinned[id]?1:0;
        e.vertices=c.vertices.size();e.indices=c.triangles.size();e.offset=prefix+payload.data.size();
        e.compressedBytes=page.data.size();e.decodedBytes=raw.size();e.vertexBytes=vbytes;e.indexBytes=ibytes;
        e.compressedDigest=Sha256(page.data);e.decodedDigest=Sha256(raw);entries.push_back(e);payload.append(page.data);
    }
    Writer directory;for(const auto& e:entries)entry(directory,e);
    Writer out;for(char c:std::string_view("DWVGPAG1"))out.word(std::uint8_t(c),1);
    for(auto n:{PagedFormatVersion,PagedRuntimeVersion,0x01020304u,PageCodecProfile,PagedHeaderBytes,PageDirectoryEntryBytes})out.word(n);
    out.word(prefix+payload.data.size(),8);out.word(entries.size());out.word(PageByteLimit);
    out.digest(source.Artifact().key);out.digest(source.ArtifactDigest());out.digest(Sha256(directory.data));
    out.word(0,8);out.word(0,8);check(out.data.size()==PagedHeaderBytes,"page header layout");
    out.append(directory.data);out.append(payload.data);return std::move(out.data);
}

std::shared_ptr<const PagedDirectory> ReadPagedDirectory(std::span<const std::byte> bytes,
    std::uint64_t total,std::shared_ptr<const PagedSource> source) {
    check(source && source->Artifact().geometry,"missing semantic page source");
    check(total<=PagedArchiveByteLimit && bytes.size()>=PagedHeaderBytes && bytes.size()<=total,"page archive byte limit");
    check(std::memcmp(bytes.data(),"DWVGPAG1",8)==0,"wrong paged magic");Reader r{bytes,8};
    check(r.word()==PagedFormatVersion && r.word()==PagedRuntimeVersion,"unsupported paged version/runtime");
    check(r.word()==0x01020304u && r.word()==PageCodecProfile,"unsupported page endian/codec");
    check(r.word()==PagedHeaderBytes && r.word()==PageDirectoryEntryBytes && r.word(8)==total,"invalid paged layout/size");
    const auto count=r.word();check(count && count==source->Artifact().geometry->clusters.size() && count<=262144,"page count mismatch");
    check(r.word()==PageByteLimit && r.digest()==source->Artifact().key && r.digest()==source->ArtifactDigest(),"page source identity mismatch");
    const auto digest=r.digest();check(r.word(8)==0 && r.word(8)==0,"nonzero paged reserved fields");
    check(bytes.size()==PagedHeaderBytes+count*PageDirectoryEntryBytes,"paged prefix length");
    check(Sha256(bytes.subspan(PagedHeaderBytes))==digest,"page directory integrity");
    const auto& h=*source->Artifact().geometry;const auto owners=ownership(h);
    auto out=std::shared_ptr<PagedDirectory>(new PagedDirectory);out->source=std::move(source);out->archiveBytes=total;
    out->identity=Sha256(bytes);out->pages.reserve(count);std::uint64_t next=bytes.size();
    for(std::uint32_t id=0;id<count;++id) {
        auto e=entry(r);const auto& c=h.clusters[id];
        check(e.id==id && e.bundle==owners.bundles[id] && e.primitive==c.primitive && e.flags==(owners.pinned[id]?1u:0u),"page logical ownership mismatch");
        check(e.vertices==c.vertices.size() && e.indices==c.triangles.size() && e.vertices<=255 && e.indices<=1536,"page geometry count mismatch");
        check(e.decodedBytes==std::uint64_t(e.vertices)*PageVertexStride+std::uint64_t(e.indices)*4 && e.decodedBytes<=PageByteLimit,"page decoded allocation limit");
        check(e.vertexBytes && e.indexBytes && std::uint64_t(e.vertexBytes)+e.indexBytes<=PageByteLimit &&
            e.compressedBytes==aligned(std::uint64_t(e.vertexBytes)+e.indexBytes) && e.compressedBytes<=PageByteLimit,"page codec range invalid");
        check(e.offset==next && e.offset<=total && e.compressedBytes<=total-e.offset && (e.offset%4)==0,"page overlapping/out-of-bounds range");
        next+=e.compressedBytes;out->decodedBytes+=e.decodedBytes;if(e.Pinned())out->pinnedBytes+=e.decodedBytes;
        out->pages.push_back(e);
    }
    check(next==total && r.at==bytes.size(),"page directory closure");return out;
}

std::vector<std::byte> DecodeGeometryPage(const PagedDirectory& directory,std::uint32_t id,
    std::span<const std::byte> bytes,std::uint64_t budget) {
    check(id<directory.Pages().size(),"unknown page ID");const auto& e=directory.Pages()[id];
    check(e.decodedBytes<=budget && e.decodedBytes<=PageByteLimit,"page decode budget exceeded");
    check(bytes.size()==e.compressedBytes && Sha256(bytes)==e.compressedDigest,"page payload integrity");
    for(auto b:bytes.subspan(e.vertexBytes+e.indexBytes))check(b==std::byte{},"nonzero page padding");
    const auto* v=reinterpret_cast<const unsigned char*>(bytes.data());const auto* i=v+e.vertexBytes;
    check(meshopt_decodeVertexVersion(v,e.vertexBytes)==1 && meshopt_decodeIndexVersion(i,e.indexBytes)==1,"incompatible meshoptimizer page bitstream");
    std::vector<std::byte> raw(e.decodedBytes);
    check(meshopt_decodeVertexBuffer(raw.data(),e.vertices,PageVertexStride,v,e.vertexBytes)==0,"invalid vertex page bitstream");
    // Decode indices into native u32 scratch, then explicitly serialize little-endian.
    // This avoids depending on the host endian or unaligned byte-vector u32 stores.
    std::vector<unsigned int> indices(e.indices);
    check(meshopt_decodeIndexSequence(indices.data(),e.indices,4,i,e.indexBytes)==0,"invalid index page bitstream");
    auto at=std::size_t(e.vertices)*PageVertexStride;
    for(auto index:indices){check(index<e.vertices,"decoded page index out of bounds");for(unsigned j=0;j<4;++j)raw[at++]=std::byte(index>>(8*j));}
    check(Sha256(raw)==e.decodedDigest,"decoded page digest mismatch");
    // Integrity is not semantics. Even a recomputed directory/payload checksum
    // cannot substitute foreign vertices, altered seams, or triangle coverage.
    check(raw==canonical(*directory.Source().Artifact().geometry,id),"decoded page differs from validated artifact geometry");
    return raw;
}
ResidentCutReference ReferenceResidentCut(const PagedDirectory& directory,
    std::span<const std::uint32_t> desired,std::span<const std::uint8_t> resident) {
    const auto& h=*directory.Source().Artifact().geometry;
    check(resident.size()==directory.Pages().size(),"resident page map shape");ValidateCut(h,desired);
    for(auto value:resident)check(value<=1,"invalid resident page state");
    std::vector<bool> chosen(h.bundles.size());for(auto id:desired)chosen.at(id)=true;
    ResidentCutReference result;
    auto ready=[&](std::uint32_t id) {
        for(auto c:h.bundles[id].clusters)if(!resident[c])return false;return true;
    };
    for(auto root:h.roots)check(ready(root),"required coarse coverage is not resident");
    auto visit=[&](auto&& self,std::uint32_t id)->void {
        const auto& b=h.bundles[id];
        if(chosen[id] || b.children.empty()){result.bundles.push_back(id);return;}
        bool complete=true;
        for(auto child:b.children)for(auto page:h.bundles[child].clusters)if(!resident[page]) {
            complete=false;result.missingPages.push_back(page);
        }
        if(!complete){result.residencyLimited=true;result.bundles.push_back(id);return;}
        for(auto child:b.children)self(self,child);
    };
    for(auto root:h.roots)visit(visit,root);
    std::sort(result.missingPages.begin(),result.missingPages.end());
    result.missingPages.erase(std::unique(result.missingPages.begin(),result.missingPages.end()),result.missingPages.end());
    ValidateCut(h,result.bundles);for(auto id:result.bundles)check(ready(id),"reference selected an unready bundle");return result;
}
} // namespace nanite_webgpu::cpu
