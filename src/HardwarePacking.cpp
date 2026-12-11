#include "nanite_webgpu/HardwarePacking.h"
#include "nanite_webgpu/TransformConventions.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace nanite_webgpu {
void ValidateCoordinateBasis(const math::Mat4& b){
 for(unsigned r=0;r<4;++r){unsigned count=0;for(unsigned c=0;c<4;++c){const float v=b.m[c*4+r];if(v!=0&&v!=1&&v!=-1)throw std::invalid_argument("coordinate basis must be a signed axis permutation; use source nodeTransform for arbitrary affine transforms");count+=v!=0;}if(count!=1)throw std::invalid_argument("coordinate basis axis count");}
 for(unsigned c=0;c<4;++c){unsigned count=0;for(unsigned r=0;r<4;++r)count+=b.m[c*4+r]!=0;if(count!=1)throw std::invalid_argument("coordinate basis axis count");}
 if(b.m[15]!=1)throw std::invalid_argument("coordinate basis must be affine");
}

HardwareVertexBaker::HardwareVertexBaker(const math::Mat4& n,const math::Mat4& b):node(n),basis(b) {
    ValidateCoordinateBasis(b);ConservativeTransformScale(n);
    handedness=(LinearDeterminant(node)<0?-1.f:1.f)*(LinearDeterminant(basis)<0?-1.f:1.f);
}
HardwareVertex BakeHardwareVertex(const Vertex& v,const math::Mat4& node,const math::Mat4& basis) {return HardwareVertexBaker(node,basis).Bake(v);}
HardwareVertex HardwareVertexBaker::Bake(const Vertex& v)const {
    const auto p=basis.multiply_vector(math::Vec3{node.m[0]*v.position.x+node.m[4]*v.position.y+node.m[8]*v.position.z+node.m[12],node.m[1]*v.position.x+node.m[5]*v.position.y+node.m[9]*v.position.z+node.m[13],node.m[2]*v.position.x+node.m[6]*v.position.y+node.m[10]*v.position.z+node.m[14]});
    auto normal=basis.multiply_vector(TransformNormal(node,v.normal));
    if(normal.length_squared()<=.000001f)normal={0,0,1};normal=normal.normalized();
    auto tangent=basis.multiply_vector(node.multiply_vector({v.tangent.x,v.tangent.y,v.tangent.z}));
    if(tangent.length_squared()>.000001f)tangent=tangent.normalized();
    HardwareVertex out={{p.x,p.y,p.z},{normal.x,normal.y,normal.z},{v.uv.x,v.uv.y},
        {v.uv1.x,v.uv1.y},{tangent.x,tangent.y,tangent.z,v.tangent.w*handedness}};
    for(float value:out.position)if(!std::isfinite(value))throw std::runtime_error("unrepresentable baked geometry position");
    for(float value:out.normal)if(!std::isfinite(value))throw std::runtime_error("unrepresentable baked normal");
    for(float value:out.tangent)if(!std::isfinite(value))throw std::runtime_error("unrepresentable baked tangent");
    for(float value:out.uv)if(!std::isfinite(value))throw std::runtime_error("nonfinite hardware UV0");
    for(float value:out.uv1)if(!std::isfinite(value))throw std::runtime_error("nonfinite hardware UV1");
    return out;
}
cpu::Digest SourceGeometryIdentity(cpu::SourceInfo source,const Mesh& mesh) {
    source.key="runtime-geometry-match-v1";source.producer="runtime-geometry-match-v1";
    source.importSettings.clear();source.content={};
    return cpu::CacheIdentity(source,mesh,cpu::Settings{});
}
HardwarePacking PackHardwareGeometry(const cpu::GeometryArtifact& artifact,std::uint64_t maxBytes,const math::Mat4& basis) {
    ValidateCoordinateBasis(basis);
    if(!artifact.geometry) throw std::runtime_error("missing validated geometry");
    const auto& h=*artifact.geometry;
    std::uint64_t count=0;
    for(const auto& c:h.clusters) {
        if(c.triangles.empty() || c.triangles.size()%3 || c.triangles.size()>3ull*h.settings.maxTriangles ||
           c.vertices.size()>h.settings.maxVertices || c.primitive>=h.fallback.primitives.size())
            throw std::runtime_error("invalid hardware cluster");
        if(c.triangles.size()>std::numeric_limits<std::uint32_t>::max()-count)
            throw std::runtime_error("hardware index addressability");
        count+=c.triangles.size();
    }
    if(h.fallback.vertices.size()>maxBytes/sizeof(HardwareVertex) || count>maxBytes/4 ||
       h.fallback.vertices.size()*sizeof(HardwareVertex)>maxBytes-count*4)
        throw std::runtime_error("hardware geometry byte budget exceeded");
    HardwarePacking result;
    auto node=math::Mat4::identity();std::copy(artifact.source.nodeTransform.begin(),artifact.source.nodeTransform.end(),node.m);
    ConservativeTransformScale(node);
    result.sourceToRender=basis*node;
    result.vertices.resize(h.fallback.vertices.size());result.indices.reserve(count);result.ranges.reserve(h.clusters.size());
    const HardwareVertexBaker baker(node,basis);
    for(std::size_t i=0;i<result.vertices.size();++i) {
        result.vertices[i]=baker.Bake(h.fallback.vertices[i]);
    }
    for(const auto& c:h.clusters) {
        result.ranges.push_back({std::uint32_t(result.indices.size()),std::uint32_t(c.triangles.size()),c.primitive});
        for(auto local:c.triangles) {
            if(local>=c.vertices.size() || c.vertices[local]>=result.vertices.size())
                throw std::runtime_error("invalid local-to-global hardware index");
            result.indices.push_back(c.vertices[local]);
        }
    }
    for(const auto& bundle:h.bundles)for(auto cluster:bundle.clusters) {
        if(cluster>=result.ranges.size())throw std::runtime_error("invalid hardware bundle reference");
        result.ranges[cluster].level=bundle.level;
    }
    return result;
}
}
