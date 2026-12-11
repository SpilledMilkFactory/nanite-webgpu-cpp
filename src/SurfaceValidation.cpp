#include "nanite_webgpu/SurfaceValidation.h"
#include "nanite_webgpu/CertifiedInterval.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace nanite_webgpu::cpu {
namespace {
using I=std::uint32_t;
using Edge=std::pair<I,I>;
struct P { long double x,y; };
struct Face { std::array<I,3> v; long double lo,hi; };
void check(bool v,const char* why) { if(!v) throw std::runtime_error(why); }
P point(const Mesh& mesh,I id,unsigned axis) {
    const auto p=mesh.vertices.at(id).position;
    const long double xyz[]={p.x,p.y,p.z};
    return {xyz[(axis+1)%3],xyz[(axis+2)%3]};
}
long double orient(P a,P b,P c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
// Ambiguous near-zero predicates are rejected for triangle orientation. Segment
// predicates below use a conservative zero band (touching is rejected unless it
// is an explicitly shared endpoint). No epsilon-based welding of attributes.
int side(P a,P b,P c) {
    const auto x=(b.x-a.x)*(c.y-a.y),y=(b.y-a.y)*(c.x-a.x);
    const auto tolerance=64*std::numeric_limits<long double>::epsilon()*(std::abs(x)+std::abs(y));
    const auto d=x-y;
    return d>tolerance?1:d < -tolerance?-1:0;
}
bool boxes(P a,P b,P c,P d) {
    return std::max(std::min(a.x,b.x),std::min(c.x,d.x))<=std::min(std::max(a.x,b.x),std::max(c.x,d.x)) &&
        std::max(std::min(a.y,b.y),std::min(c.y,d.y))<=std::min(std::max(a.y,b.y),std::max(c.y,d.y));
}
bool inSegment(P p,P a,P b) { return boxes(p,p,a,b) && side(a,b,p)==0; }
struct Surface {
    std::vector<Face> faces;
    std::set<Edge> boundary;
};
Surface validate(const Mesh& mesh,std::span<const I> data,unsigned axis,int sign) {
    check(!data.empty() && data.size()%3==0 && data.size()<=4096*3,"replacement validation work limit");
    Surface result;
    std::map<Edge,std::vector<Edge>> edges;
    std::map<I,std::vector<Edge>> links;
    std::set<std::array<I,3>> unique;
    for(std::size_t i=0;i<data.size();i+=3) {
        const std::array<I,3> t{data[i],data[i+1],data[i+2]};
        const auto a=point(mesh,t[0],axis),b=point(mesh,t[1],axis),c=point(mesh,t[2],axis);
        check(side(a,b,c)==sign,"replacement foldover, collapse, or ambiguous projection");
        const auto edgeScale=std::max({(a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y),
            (b.x-c.x)*(b.x-c.x)+(b.y-c.y)*(b.y-c.y),
            (c.x-a.x)*(c.x-a.x)+(c.y-a.y)*(c.y-a.y)});
        check(std::abs(orient(a,b,c))>64*std::numeric_limits<long double>::epsilon()*edgeScale,
            "numerically collapsed projected triangle");
        auto canonical=t; std::sort(canonical.begin(),canonical.end());
        check(unique.insert(canonical).second,"duplicate replacement triangle");
        result.faces.push_back({t,std::min({a.x,b.x,c.x}),std::max({a.x,b.x,c.x})});
        for(unsigned k=0;k<3;++k) {
            auto x=t[k],y=t[(k+1)%3];
            edges[std::minmax(x,y)].push_back({x,y});
            links[x].push_back(std::minmax(y,t[(k+2)%3]));
        }
    }
    std::map<I,unsigned> in,out;
    for(const auto& [edge,directions]:edges) {
        (void)edge;
        check(directions.size()<=2,"nonmanifold replacement edge");
        if(directions.size()==2) check(directions[0].first==directions[1].second &&
            directions[0].second==directions[1].first,"inconsistent replacement orientation");
        else { auto e=directions[0]; result.boundary.insert(e); ++out[e.first]; ++in[e.second]; }
    }
    check(!result.boundary.empty(),"replacement is not a graph patch with a boundary");
    for(const auto& [v,fan]:links) {
        check((in[v]==0 && out[v]==0) || (in[v]==1 && out[v]==1),"pinched replacement boundary");
        std::map<I,std::vector<I>> graph;
        for(auto [a,b]:fan) { graph[a].push_back(b); graph[b].push_back(a); }
        unsigned ends=0;
        for(const auto& [id,n]:graph) { (void)id; check(n.size()==1 || n.size()==2,"nonmanifold vertex link"); ends+=n.size()==1; }
        check(ends==(in[v]?2u:0u),"invalid vertex link endpoints");
        std::set<I> visited; std::vector<I> pending{graph.begin()->first};
        while(!pending.empty()) { auto id=pending.back(); pending.pop_back();
            if(visited.insert(id).second) for(auto n:graph.at(id)) pending.push_back(n); }
        check(visited.size()==graph.size(),"disconnected replacement vertex link");
    }
    // X-sorted broad phase, capped comparisons; never silently omit a pair.
    // No acceleration/performance qualification is implied by this experiment.
    struct Segment { Edge ids; P a,b; long double lo,hi; };
    std::vector<Segment> segments;
    for(const auto& [e,d]:edges) { (void)d; auto a=point(mesh,e.first,axis),b=point(mesh,e.second,axis);
        segments.push_back({e,a,b,std::min(a.x,b.x),std::max(a.x,b.x)}); }
    std::sort(segments.begin(),segments.end(),[](const auto& a,const auto& b){return a.lo<b.lo || (a.lo==b.lo && a.ids<b.ids);});
    std::size_t work=0;
    for(std::size_t i=0;i<segments.size();++i) for(std::size_t j=i+1;j<segments.size() && segments[j].lo<=segments[i].hi;++j) {
        check(++work<=4000000,"replacement intersection work limit");
        const auto& a=segments[i]; const auto& b=segments[j];
        if(!boxes(a.a,a.b,b.a,b.b)) continue;
        I shared=std::numeric_limits<I>::max();
        for(auto x:{a.ids.first,a.ids.second}) if(x==b.ids.first || x==b.ids.second) shared=x;
        if(shared!=std::numeric_limits<I>::max()) {
            auto origin=point(mesh,shared,axis);
            auto x=point(mesh,a.ids.first==shared?a.ids.second:a.ids.first,axis);
            auto y=point(mesh,b.ids.first==shared?b.ids.second:b.ids.first,axis);
            if(side(origin,x,y)==0) check((x.x-origin.x)*(y.x-origin.x)+(x.y-origin.y)*(y.y-origin.y)<0,
                "overlapping edges at shared vertex");
            continue;
        }
        const int s0=side(a.a,a.b,b.a),s1=side(a.a,a.b,b.b),s2=side(b.a,b.b,a.a),s3=side(b.a,b.b,a.b);
        check(!((s0*s1<0 && s2*s3<0) || inSegment(a.a,b.a,b.b) || inSegment(a.b,b.a,b.b) ||
            inSegment(b.a,a.a,a.b) || inSegment(b.b,a.a,a.b)),"replacement projected self-intersection");
    }
    std::sort(result.faces.begin(),result.faces.end(),[](const Face& a,const Face& b){return a.lo<b.lo || (a.lo==b.lo && a.v<b.v);});
    for(std::size_t i=0;i<result.faces.size();++i) for(std::size_t j=i+1;j<result.faces.size() && result.faces[j].lo<=result.faces[i].hi;++j) {
        check(++work<=4000000,"replacement overlap work limit");
        const auto& a=result.faces[i]; const auto& b=result.faces[j];
        for(unsigned direction=0;direction<2;++direction) {
            const auto& from=direction?a:b; const auto& into=direction?b:a;
            for(auto id:from.v) {
                if(std::find(into.v.begin(),into.v.end(),id)!=into.v.end()) continue;
                const auto p=point(mesh,id,axis);
                bool inside=true;
                for(unsigned k=0;k<3;++k) inside &= sign*side(point(mesh,into.v[k],axis),point(mesh,into.v[(k+1)%3],axis),p)>=0;
                check(!inside,"overlapping or nested replacement components");
            }
        }
    }
    return result;
}
}

void ValidateReplacementSurface(const Mesh& mesh,std::span<const I> fine,std::span<const I> coarse) {
    check(!fine.empty() && fine.size()%3==0,"invalid fine replacement indices");
    const std::set<I> sourceVertices(fine.begin(),fine.end());
    for(auto id:coarse) check(sourceVertices.contains(id),"replacement vertex/attribute outside child region");
    // Choose from the CHILD region, never from an untrusted coarse candidate. A
    // curved patch can face any direction. Non-graph patches stall conservatively.
    std::array<long double,3> normal{};
    for(unsigned axis=0;axis<3;++axis) for(std::size_t i=0;i<fine.size();i+=3)
        normal[axis]+=orient(point(mesh,fine[i],axis),point(mesh,fine[i+1],axis),point(mesh,fine[i+2],axis));
    unsigned axis=0;
    for(unsigned k=1;k<3;++k) if(std::abs(normal[k])>std::abs(normal[axis])) axis=k;
    check(std::isfinite(normal[axis]) && normal[axis]!=0,"replacement has no oriented graph projection");
    const int sign=normal[axis]>0?1:-1;
    const auto source=validate(mesh,fine,axis,sign);
    const auto target=validate(mesh,coarse,axis,sign);
    check(source.boundary==target.boundary,"replacement directed boundary/domain mismatch");
}
double ConservativeReplacementError(const Mesh& mesh,std::span<const I> fine,std::span<const I> coarse) {
    using interval::R;
    std::array<long double,3> normal{};
    for(unsigned axis=0;axis<3;++axis)for(std::size_t t=0;t<fine.size();t+=3)
        normal[axis]+=orient(point(mesh,fine[t],axis),point(mesh,fine[t+1],axis),point(mesh,fine[t+2],axis));
    unsigned axis=0;for(unsigned k=1;k<3;++k)if(std::abs(normal[k])>std::abs(normal[axis]))axis=k;
    double minimum=INFINITY,maximum=-INFINITY;
    for(auto id:fine){const auto p=mesh.vertices.at(id).position;const double xyz[]={p.x,p.y,p.z};minimum=std::min(minimum,xyz[axis]);maximum=std::max(maximum,xyz[axis]);}
    // Both graph surfaces are convex combinations of these retained source
    // heights over the same domain. A constant height is exactly identical
    // geometry, not a sampled/epsilon decision. Otherwise the height span is
    // an independent conservative ceiling on the correspondence displacement.
    if(minimum==maximum)return 0;
    const double heightSpan=std::nextafter(maximum-minimum,INFINITY);
    struct Plane { double x,y,z,xmin,xmax,ymin,ymax;R dx,dy; };
    auto planes=[&](std::span<const I> data){std::vector<Plane> output;
        for(std::size_t t=0;t<data.size();t+=3) {
            std::array<std::array<double,3>,3> p;
            for(unsigned k=0;k<3;++k){auto v=mesh.vertices.at(data[t+k]).position;double xyz[]={v.x,v.y,v.z};
                p[k]={xyz[(axis+1)%3],xyz[(axis+2)%3],xyz[axis]};}
            auto ax=R(p[1][0])-R(p[0][0]),ay=R(p[1][1])-R(p[0][1]),az=R(p[1][2])-R(p[0][2]);
            auto bx=R(p[2][0])-R(p[0][0]),by=R(p[2][1])-R(p[0][1]),bz=R(p[2][2])-R(p[0][2]);
            auto denominator=ax*by-ay*bx;
            output.push_back({p[0][0],p[0][1],p[0][2],std::min({p[0][0],p[1][0],p[2][0]}),std::max({p[0][0],p[1][0],p[2][0]}),
                std::min({p[0][1],p[1][1],p[2][1]}),std::max({p[0][1],p[1][1],p[2][1]}),
                (az*by-ay*bz)/denominator,(ax*bz-az*bx)/denominator});
        }return output;};
    auto a=planes(fine),b=planes(coarse);double error=0;std::uint64_t work=0;
    auto height=[](const Plane& p,double x,double y){return R(p.z)+p.dx*(R(x)-R(p.x))+p.dy*(R(y)-R(p.y));};
    for(const auto& p:a)for(const auto& q:b) {
        check(++work<=4000000,"error correspondence work limit");
        double loX=std::max(p.xmin,q.xmin),hiX=std::min(p.xmax,q.xmax),loY=std::max(p.ymin,q.ymin),hiY=std::min(p.ymax,q.ymax);
        if(loX>hiX || loY>hiY)continue;
        // Their actual triangle intersection is contained in this rectangle.
        // The height difference is affine; extrema on a rectangle are at its
        // corners. Interval planes enclose arithmetic error, not sampled data.
        for(auto x:{loX,hiX})for(auto y:{loY,hiY}) {
            auto delta=height(p,x,y)-height(q,x,y);
            check(std::isfinite(delta.lo) && std::isfinite(delta.hi),"nonfinite correspondence error");
            error=std::max({error,std::abs(delta.lo),std::abs(delta.hi)});
        }
    }
    return std::min(std::nextafter(error,INFINITY),heightSpan);
}
}
