#pragma once
#include "GeometryCook.h"

namespace nanite_webgpu::cpu {
using Digest=std::array<std::uint8_t,32>;
inline constexpr std::uint32_t ArtifactFormatVersion=1,CookerVersion=1,ArtifactLayoutVersion=2;
Digest Sha256(std::span<const std::byte> bytes);
std::string Hex(Digest);
std::string GeometryProducerProfile();
struct SourceInfo {
    std::string key="fixture",importSettings,producer=GeometryProducerProfile();
    Digest content{};
    std::uint32_t mesh=0,node=0,materialCount=16;
    std::array<float,16> nodeTransform{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
};
struct GeometryArtifact {
    SourceInfo source;std::shared_ptr<const Hierarchy> geometry;Digest key{};
    std::uint64_t serializedBytes=0,fallbackBytes=0; // reader-observed section sizes
};
Digest CacheIdentity(const SourceInfo&,const Mesh&,const Settings&);
std::vector<std::byte> SerializeArtifact(const SourceInfo&,const Hierarchy&);
GeometryArtifact ReadArtifact(std::span<const std::byte>,std::uint64_t byteBudget=256ull<<20,
    std::uint64_t workingByteBudget=512ull<<20);
}
