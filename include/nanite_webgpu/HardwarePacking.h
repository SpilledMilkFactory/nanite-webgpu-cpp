#pragma once
#include "ReferenceSelector.h"
#include "GeometryArtifact.h"
namespace nanite_webgpu {
// Interleaved vertex-pulling layout. Material belongs to the cluster, not the vertex.
struct HardwareVertex { float position[3],normal[3],uv[2],uv1[2],tangent[4]; };
static_assert(sizeof(HardwareVertex)==56);
struct HardwareRange { std::uint32_t firstIndex=0,indexCount=0,primitive=0,level=0; };
// Runtime streaming extension 1, never a serialized CPU/page/package record.
struct GpuPageMapping {
    std::uint32_t logical=0,slot=UINT32_MAX,generation=0,expectedGeneration=0;
    std::uint32_t firstVertex=0,vertexCount=0,firstIndex=UINT32_MAX,indexCount=0;
};
static_assert(sizeof(GpuPageMapping)==32 && offsetof(GpuPageMapping,firstVertex)==16);
struct HardwarePacking {
    std::vector<HardwareVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<HardwareRange> ranges;
    math::Mat4 sourceToRender=math::Mat4::identity();
};
// A basis is a signed axis permutation. Arbitrary affine transforms belong to SourceInfo::nodeTransform.
void ValidateCoordinateBasis(const math::Mat4&);
// Explicit revision-transition preparation, never called by selection/frame encoding.
HardwarePacking PackHardwareGeometry(const cpu::GeometryArtifact&, std::uint64_t maxBytes, const math::Mat4& coordinateBasis=math::Mat4::identity());
// Low-level scalar bake; caller has validated node and signed-axis basis once per batch.
class HardwareVertexBaker {
    math::Mat4 node,basis;float handedness=1;
public:
    HardwareVertexBaker(const math::Mat4& node,const math::Mat4& coordinateBasis=math::Mat4::identity());
    HardwareVertex Bake(const Vertex&)const;
};
HardwareVertex BakeHardwareVertex(const Vertex&,const math::Mat4& node,const math::Mat4& coordinateBasis=math::Mat4::identity());
// Canonical semantic coherence check at explicit adoption, not a filesystem
// timestamp or a per-frame hash. Ignores producer/path/content bytes, retains
// source mesh/node/material identities, node transform and every fallback attribute.
cpu::Digest SourceGeometryIdentity(cpu::SourceInfo,const Mesh&);
}
