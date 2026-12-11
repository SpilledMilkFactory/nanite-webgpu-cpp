#pragma once
#include "nanite_webgpu/GeometryCook.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
namespace nanite_webgpu::cpu::detail {
using Index=std::uint32_t;using Edge=std::pair<Index,Index>;using Triangle=std::array<Index,3>;
inline void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
template<class M> std::array<double,3> position(const M& mesh,Index i) {
    require(i<mesh.vertices.size(),"invalid position index");const auto p=mesh.vertices[i].position; return {p.x,p.y,p.z};
}
inline Bounds bounds(const Mesh& mesh,const std::vector<Index>& indices) {
    require(!indices.empty(),"empty representation");
    Bounds b; b.minimum.fill(std::numeric_limits<double>::infinity());
    b.maximum.fill(-std::numeric_limits<double>::infinity());
    for(auto i:indices) { auto p=position(mesh,i);
        for(int k=0;k<3;++k) { b.minimum[k]=std::min(b.minimum[k],p[k]); b.maximum[k]=std::max(b.maximum[k],p[k]); }
    }
    return b;
}
inline Bounds merge(Bounds a,Bounds b) {
    for(int k=0;k<3;++k) { a.minimum[k]=std::min(a.minimum[k],b.minimum[k]); a.maximum[k]=std::max(a.maximum[k],b.maximum[k]); }
    return a;
}
inline bool encloses(Bounds a,Bounds b) {
    for(int k=0;k<3;++k) if(!std::isfinite(a.minimum[k]) || !std::isfinite(a.maximum[k]) ||
        a.minimum[k]>b.minimum[k] || a.maximum[k]<b.maximum[k]) return false;
    return true;
}
inline std::map<Edge,unsigned> edgeCounts(const std::vector<Index>& indices) {
    std::map<Edge,unsigned> result;
    for(std::size_t t=0;t<indices.size();t+=3) for(unsigned k=0;k<3;++k) {
        auto a=indices[t+k],b=indices[t+(k+1)%3];
        ++result[std::minmax(a,b)];
    }
    return result;
}
inline std::set<Edge> boundary(const std::vector<Index>& indices) {
    std::set<Edge> result;
    for(auto [e,count]:edgeCounts(indices)) if(count==1) result.insert(e);
    return result;
}
inline std::vector<Triangle> triangles(const std::vector<Index>& indices) {
    require(indices.size()%3==0,"nontriangle indices");
    std::vector<Triangle> result;
    for(std::size_t t=0;t<indices.size();t+=3) {
        Triangle v{indices[t],indices[t+1],indices[t+2]};
        if(v[1]<v[0] && v[1]<v[2]) v={v[1],v[2],v[0]};
        else if(v[2]<v[0] && v[2]<v[1]) v={v[2],v[0],v[1]};
        result.push_back(v);
    }
    std::sort(result.begin(),result.end()); return result;
}
inline std::vector<Index> indices(const Hierarchy& h,const Bundle& b) {
    std::vector<Index> result;
    for(auto id:b.clusters) {
        const auto& cluster=h.clusters.at(id);
        require(cluster.primitive==b.primitive,"cluster material/primitive mismatch");
        require(cluster.triangles.size()<=3ull*h.settings.maxGlobalTriangles-result.size(),"expanded bundle index budget exceeded");
        for(auto local:cluster.triangles) result.push_back(cluster.vertices.at(local));
    }
    return result;
}
}
