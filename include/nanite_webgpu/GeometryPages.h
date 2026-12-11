#pragma once
#include "GeometryArtifact.h"

namespace nanite_webgpu::cpu {

inline constexpr std::uint32_t PagedFormatVersion=1, PagedRuntimeVersion=1;
inline constexpr std::uint32_t PageCodecProfile=1, PageVertexStride=128;
inline constexpr std::uint32_t PageByteLimit=65536, PagedHeaderBytes=160, PageDirectoryEntryBytes=112;
inline constexpr std::uint64_t PagedArchiveByteLimit=256ull<<20;

// Constructed only by the existing semantic artifact reader. This is a companion
// to the paged archive, not a validation flag read from disk. No GPU resources.
class PagedSource {
public:
    const GeometryArtifact& Artifact()const noexcept{return artifact;}
    const Digest& ArtifactDigest()const noexcept{return digest;}
private:
    GeometryArtifact artifact;
    Digest digest{};
    PagedSource()=default;
    friend std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte>);
    friend std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte>,std::uint64_t,std::uint64_t);
};
std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte> artifact);
std::shared_ptr<const PagedSource> ReadPagedSource(std::span<const std::byte> artifact,std::uint64_t fileBudget,std::uint64_t workingBudget);

struct PageEntry {
    std::uint32_t id=0,bundle=0,primitive=0,flags=0,vertices=0,indices=0;
    std::uint64_t offset=0;
    std::uint32_t compressedBytes=0,decodedBytes=0,vertexBytes=0,indexBytes=0;
    Digest compressedDigest{},decodedDigest{};
    bool Pinned()const noexcept{return (flags&1)!=0;}
};

// Immutable, independently validated directory. Page ID == stable CPU cluster ID.
// No interpage dictionaries: each bundle depends on its complete cluster-page list.
class PagedDirectory {
public:
    const std::vector<PageEntry>& Pages()const noexcept{return pages;}
    const PagedSource& Source()const noexcept{return *source;}
    const Digest& Identity()const noexcept{return identity;}
    std::uint64_t ArchiveBytes()const noexcept{return archiveBytes;}
    std::uint64_t MetadataBytes()const noexcept{return PagedHeaderBytes+pages.size()*PageDirectoryEntryBytes;}
    std::uint64_t DecodedBytes()const noexcept{return decodedBytes;}
    std::uint64_t PinnedBytes()const noexcept{return pinnedBytes;}
private:
    std::shared_ptr<const PagedSource> source;
    std::vector<PageEntry> pages;
    Digest identity{};
    std::uint64_t archiveBytes=0,decodedBytes=0,pinnedBytes=0;
    PagedDirectory()=default;
    friend std::shared_ptr<const PagedDirectory> ReadPagedDirectory(
        std::span<const std::byte>,std::uint64_t,std::shared_ptr<const PagedSource>);
};

// Offline/source-independent conversion. Never invoked by ordinary frame rendering.
std::vector<std::byte> SerializePagedGeometry(const PagedSource&);
// Only the prefix is required: exactly header + directory, no fine payload reads.
std::shared_ptr<const PagedDirectory> ReadPagedDirectory(std::span<const std::byte> prefix,
    std::uint64_t completeArchiveBytes,std::shared_ptr<const PagedSource>);
// Caller admits this exact decoded size plus <=64 KiB input and <=64 KiB semantic
// comparison scratch before scheduling. Preserves every source-vertex bit and index.
std::vector<std::byte> DecodeGeometryPage(const PagedDirectory&,std::uint32_t id,
    std::span<const std::byte> compressed,std::uint64_t decodedBudget=PageByteLimit);

struct ResidentCutReference {
    std::vector<std::uint32_t> bundles,missingPages;
    bool residencyLimited=false;
};
// Device-free residency oracle for tests of the future GPU extension. Desired IDs
// come from an independently validated complete cut (e.g. the unchanged M3 oracle).
// This is NOT called by the production per-frame renderer and does not select LOD.
ResidentCutReference ReferenceResidentCut(const PagedDirectory&,
    std::span<const std::uint32_t> desired,std::span<const std::uint8_t> residentPages);

} // namespace nanite_webgpu::cpu
