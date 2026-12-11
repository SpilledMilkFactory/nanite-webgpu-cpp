#include "GeometryStructural.h"
#include "nanite_webgpu/SurfaceValidation.h"
#include "nanite_webgpu/GlobalValidation.h"
namespace nanite_webgpu::cpu {
namespace {
using namespace detail;
template<class M> void validateInput(const M& mesh,const Settings& s) {
    // Interval certificates cannot be used in a thread that flushes subnormal
    // values or treats source float32 denormals as zero.
    volatile double normalD=std::numeric_limits<double>::min();
    volatile float normalF=std::numeric_limits<float>::min();
    volatile float subF=std::numeric_limits<float>::denorm_min();
    require(std::numeric_limits<double>::is_iec559 && std::numeric_limits<float>::is_iec559 &&
        normalD*.5!=0 && normalF*.5f!=0 && double(subF)==double(std::numeric_limits<float>::denorm_min()),
        "unsupported floating-point profile: preserve IEEE subnormals");
    require(s.maxVertices>=16 && s.maxVertices<=255 && s.maxTriangles>=4 && s.maxTriangles<=512 &&
        s.maxTriangles%4==0 && s.targetGroupSize>=2 && s.targetGroupSize<=8 && s.maxLevels>0 && s.maxLevels<=24 &&
        std::isfinite(s.absoluteError) && s.absoluteError>=0,"invalid cook settings");
    require(s.maxInputBytes<=(128ull<<20) && s.maxWorkingBytes<=(512ull<<20) &&
        s.maxVerticesTotal<=1000000 && s.maxIndicesTotal<=3000000 && s.maxGlobalTriangles && s.maxGlobalTriangles<=262144 &&
        s.globalWorkBudget && s.globalWorkBudget<=100000000 && s.candidateWorkBudget && s.candidateWorkBudget<=100000000,"invalid resource policy");
    require(mesh.name.size()<=4096 && mesh.primitives.size()<=65536 && mesh.indices.size()/3<=s.maxGlobalTriangles,"source metadata/geometry budget exceeded");
    require(!mesh.vertices.empty() && !mesh.indices.empty() && !mesh.primitives.empty(),"empty cook input");
    require(!mesh.hasMorphTargets && !mesh.hasSkinAttributes,"deforming source: conventional fallback required");
    require(mesh.vertices.size()<=s.maxVerticesTotal && mesh.indices.size()<=s.maxIndicesTotal,"cook input count budget exceeded");
    require(mesh.vertices.size()*sizeof(Vertex)+mesh.indices.size()*4ull<=s.maxInputBytes,"cook input byte budget exceeded");
    for(const auto& v:mesh.vertices) {
        for(float value:{v.position.x,v.position.y,v.position.z,v.normal.x,v.normal.y,v.normal.z,
            v.uv.x,v.uv.y,v.uv1.x,v.uv1.y,v.tangent.x,v.tangent.y,v.tangent.z,v.tangent.w})
            require(std::isfinite(value),"nonfinite vertex");
        for(float weight:v.weights) require(weight==0,"skinned geometry: conventional fallback required");
    }
    std::size_t next=0;
    for(const auto& p:mesh.primitives) {
        require(p.firstIndex==next && p.indexCount && p.indexCount%3==0 &&
            p.indexCount<=mesh.indices.size()-next && p.materialIndex>=-1,"invalid primitive ranges");
        next+=p.indexCount;
    }
    require(next==mesh.indices.size(),"incomplete primitive ranges");
    for(auto i:mesh.indices) require(i<mesh.vertices.size(),"invalid vertex index");
    for(std::size_t i=0;i<mesh.indices.size();i+=3) {
        auto a=position(mesh,mesh.indices[i]),b=position(mesh,mesh.indices[i+1]),c=position(mesh,mesh.indices[i+2]);
        double x=(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]);
        double y=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]);
        double z=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        require(x*x+y*y+z*z>0,"degenerate triangle: conventional fallback required");
    }
}
}

std::uint64_t EstimateCookAdmission(MeshView input,const Settings& s) {
    validateInput(input,s);
    const std::uint64_t planned=input.vertices.size()*512ull+input.indices.size()*2048ull;
    require(planned<=s.maxWorkingBytes,"planned working-set budget exceeded");return planned;
}

void ValidateCut(const Hierarchy& h,std::span<const Index> cut) {
    std::vector<unsigned char> covered(h.bundles.size(),0);
    std::function<void(Index,unsigned)> mark=[&](Index id,unsigned depth) {
        require(depth<=h.settings.maxLevels,"cut traversal depth budget exceeded");
        require(id<h.bundles.size() && !covered[id],"duplicate or invalid coverage"); covered[id]=1;
        for(auto child:h.bundles[id].children) { require(child<id,"cyclic hierarchy"); mark(child,depth+1); }
    };
    for(auto id:cut) mark(id,0);
    for(Index i=0;i<h.bundles.size();++i) if(h.bundles[i].children.empty()) require(covered[i],"missing leaf region");
}

void ValidateHierarchy(const Hierarchy& h) {
    validateInput(h.fallback,h.settings);
    require(!h.clusters.empty() && h.clusters.size()<=h.settings.maxGlobalTriangles &&
        !h.bundles.empty() && h.bundles.size()<=h.settings.maxGlobalTriangles,"hierarchy record count budget exceeded");
    require(std::uint64_t(h.stalledGroups)+h.rejectedGroups<=h.fallback.indices.size()*std::uint64_t(h.settings.maxLevels),"invalid diagnostic group counts");
    std::uint64_t storedIndices=0;
    for(const auto& c:h.clusters){
        require(!c.triangles.empty() && !c.vertices.empty() && c.triangles.size()%3==0 && c.triangles.size()<=3ull*h.settings.maxTriangles && c.vertices.size()<=h.settings.maxVertices,"cluster admission limits exceeded");
        std::array<bool,256> used{};for(auto v:c.triangles){require(v<c.vertices.size(),"invalid meshlet-local vertex reference");used[v]=true;}
        for(std::size_t v=0;v<c.vertices.size();++v)require(used[v] && c.vertices[v]<h.fallback.vertices.size(),"unused or invalid meshlet source reference");
        auto unique=c.vertices;std::sort(unique.begin(),unique.end());require(std::adjacent_find(unique.begin(),unique.end())==unique.end(),"duplicate meshlet source vertex");
        storedIndices+=c.triangles.size();
        require(storedIndices<=3ull*h.settings.maxGlobalTriangles,"stored hierarchy triangle budget exceeded");
    }
    ValidateSourceGlobal(h);
    require(!h.bundles.empty() && h.bundles.size()<=h.fallback.indices.size(),"invalid bundle count");
    std::vector<unsigned> owners(h.bundles.size(),0),clusterOwners(h.clusters.size(),0);
    std::vector<std::vector<Index>> finest(h.fallback.primitives.size());
    for(Index id=0;id<h.bundles.size();++id) {
        const auto& b=h.bundles[id];
        require(b.primitive<h.fallback.primitives.size() && !b.clusters.empty() &&
            b.level<=h.settings.maxLevels &&
            b.children.size()<=12 &&
            std::isfinite(b.positionalBound) && b.positionalBound>=0 &&
            std::isfinite(b.simplifierMetric) && b.simplifierMetric>=0,"invalid bundle");
        const auto data=indices(h,b);
        require(encloses(b.bounds,bounds(h.fallback,data)),"nonconservative bundle bounds");
        for(auto cluster:b.clusters) {
            require(++clusterOwners.at(cluster)==1,"shared cluster outside bundle");
            const auto& c=h.clusters[cluster];
            require(!c.vertices.empty() && c.vertices.size()<=h.settings.maxVertices && !c.triangles.empty() &&
                c.triangles.size()%3==0 && c.triangles.size()<=3*h.settings.maxTriangles,"invalid meshlet limits");
            std::vector<Index> expanded;
            for(auto t:c.triangles) expanded.push_back(c.vertices.at(t));
            require(encloses(c.bounds,bounds(h.fallback,expanded)),"nonconservative meshlet bounds");
        }
        if(b.children.empty()) {
            require(b.level==0 && b.positionalBound==0,"invalid finest error/level");
            auto& source=finest[b.primitive]; source.insert(source.end(),data.begin(),data.end());
        } else {
            std::vector<Index> fine;
            for(auto child:b.children) {
                require(child<id && ++owners[child]==1,"invalid parent dependency");
                const auto& c=h.bundles[child];
                require(c.primitive==b.primitive && c.level<b.level && b.positionalBound>=c.positionalBound &&
                    encloses(b.bounds,c.bounds),"incompatible parent/child bounds/error/material");
                auto part=indices(h,c); fine.insert(fine.end(),part.begin(),part.end());
            }
            require(boundary(fine)==boundary(data),"incompatible replacement boundary");
            ValidateReplacementSurface(h.fallback,fine,data);
            double childError=0;for(auto child:b.children)childError=std::max(childError,h.bundles[child].positionalBound);
            const auto localError=ConservativeReplacementError(h.fallback,fine,data);
            const auto needed=(childError==0 && localError==0)?0:std::nextafter(childError+localError,INFINITY);
            require(b.positionalBound>=needed,"understated positional error");
        }
    }
    for(auto root:h.roots) require(root<h.bundles.size() && ++owners[root]==1,"invalid root");
    require(std::all_of(owners.begin(),owners.end(),[](auto n){return n==1;}),"unreachable bundle");
    require(std::all_of(clusterOwners.begin(),clusterOwners.end(),[](auto n){return n==1;}),"unreachable cluster");
    for(Index p=0;p<h.fallback.primitives.size();++p) {
        auto primitive=h.fallback.primitives[p];
        std::vector<Index> source(h.fallback.indices.begin()+primitive.firstIndex,
            h.fallback.indices.begin()+primitive.firstIndex+primitive.indexCount);
        require(triangles(source)==triangles(finest[p]),"finest triangle coverage mismatch");
    }
    ValidateCut(h,h.roots);
    ValidateGlobal(h);
}
} // namespace nanite_webgpu::cpu
