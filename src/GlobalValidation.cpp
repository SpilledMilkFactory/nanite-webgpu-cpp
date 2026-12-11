#include "nanite_webgpu/GlobalValidation.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace nanite_webgpu::cpu {
namespace {
using I=std::uint32_t;
using V=std::array<double,3>;
using Edge=std::pair<I,I>;
void check(bool v,const char* why) { if(!v) throw std::runtime_error(why); }
// IEEE binary64 outward interval operations. No fast-math, global rounding-mode
// changes, toleranced welding, or assumption that a near-zero determinant is zero.
struct R { double lo,hi; };
double down(double x) { return std::nextafter(x,-INFINITY); }
double up(double x) { return std::nextafter(x,INFINITY); }
R operator+(R a,R b) { return {down(a.lo+b.lo),up(a.hi+b.hi)}; }
R operator-(R a,R b) { return {down(a.lo-b.hi),up(a.hi-b.lo)}; }
R operator*(R a,R b) {
    double p[]={a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    return {down(*std::min_element(p,p+4)),up(*std::max_element(p,p+4))};
}
using RV=std::array<R,3>;
V sub(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
V cross(V a,V b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
RV difference(V a,V b) { RV r;for(unsigned k=0;k<3;++k)r[k]=R{a[k],a[k]}-R{b[k],b[k]};return r; }
RV cross(RV a,RV b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
R dot(RV a,RV b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
RV exact(V a) { return {R{a[0],a[0]},R{a[1],a[1]},R{a[2],a[2]}}; }
V normalized(V a) {
    double s=std::max({std::abs(a[0]),std::abs(a[1]),std::abs(a[2])});
    if(!std::isfinite(s) || s==0)return {};
    for(auto& x:a)x/=s;return a;
}
struct Triangle { std::array<V,3> p; std::array<I,3> ids; std::array<bool,3> protectedEdge; Bounds box; I bundle; bool leaf; };
Bounds combine(Bounds a,const Bounds& b) {
    for(unsigned k=0;k<3;++k){a.minimum[k]=std::min(a.minimum[k],b.minimum[k]);a.maximum[k]=std::max(a.maximum[k],b.maximum[k]);}return a;
}
bool overlaps(const Bounds& a,const Bounds& b) {
    for(unsigned k=0;k<3;++k)if(a.maximum[k]<b.minimum[k] || b.maximum[k]<a.minimum[k])return false;return true;
}
std::vector<I> expanded(const Hierarchy& h,const Bundle& b) {
    std::vector<I> r;
    for(auto id:b.clusters)for(auto v:h.clusters.at(id).triangles)r.push_back(h.clusters.at(id).vertices.at(v));return r;
}
void append(std::vector<Triangle>& output,const Hierarchy& h,std::span<const I> data,I bundle,bool leaf) {
    check(data.size()%3==0,"global invalid triangle count");
    std::map<Edge,unsigned> edges;
    for(std::size_t t=0;t<data.size();t+=3)for(unsigned k=0;k<3;++k)++edges[std::minmax(data[t+k],data[t+(k+1)%3])];
    for(std::size_t t=0;t<data.size();t+=3) {
        Triangle tri;tri.bundle=bundle;tri.leaf=leaf;
        tri.box.minimum.fill(INFINITY);tri.box.maximum.fill(-INFINITY);
        for(unsigned k=0;k<3;++k) {
            tri.ids[k]=data[t+k];
            auto p=h.fallback.vertices.at(data[t+k]).position;tri.p[k]={p.x,p.y,p.z};
            tri.protectedEdge[k]=edges.at(std::minmax(data[t+k],data[t+(k+1)%3]))==1;
            for(unsigned d=0;d<3;++d){check(std::isfinite(tri.p[k][d]),"global nonfinite position");
                tri.box.minimum[d]=std::min(tri.box.minimum[d],tri.p[k][d]);tri.box.maximum[d]=std::max(tri.box.maximum[d],tri.p[k][d]);}
        }
        output.push_back(tri);
    }
}
bool strictSeparation(const Triangle& a,const Triangle& b,V axis) {
    axis=normalized(axis);if(axis==V{})return false;
    R ar{INFINITY,-INFINITY},br=ar;
    for(auto p:a.p){auto d=dot(exact(p),exact(axis));ar.lo=std::min(ar.lo,d.lo);ar.hi=std::max(ar.hi,d.hi);}
    for(auto p:b.p){auto d=dot(exact(p),exact(axis));br.lo=std::min(br.lo,d.lo);br.hi=std::max(br.hi,d.hi);}
    return ar.hi<br.lo || br.hi<ar.lo;
}
bool contactPlane(const Triangle& a,const Triangle& b,V origin,RV axis,std::span<const V> shared,std::span<const V> definingZero={}) {
    struct Half {int sign=0;bool extra=false;};
    auto half=[&](const Triangle& t){Half result;
        for(auto p:t.p) {
            if(std::find(shared.begin(),shared.end(),p)!=shared.end())continue;
            if(std::find(definingZero.begin(),definingZero.end(),p)!=definingZero.end()){result.extra=true;continue;}
            const auto r=dot(difference(p,origin),axis);
            const int next=r.lo>0?1:r.hi<0?-1:0;
            if(!next || (result.sign && result.sign!=next))return Half{};result.sign=next;
        }return result;};
    auto x=half(a),y=half(b);
    return x.sign && y.sign && x.sign==-y.sign && !(x.extra && y.extra);
}
bool safe(const Triangle& a,const Triangle& b) {
    if(!overlaps(a.box,b.box))return true;
    std::array<V,3> ea,eb;
    for(unsigned k=0;k<3;++k){ea[k]=sub(a.p[(k+1)%3],a.p[k]);eb[k]=sub(b.p[(k+1)%3],b.p[k]);}
    const auto na=cross(ea[0],ea[1]),nb=cross(eb[0],eb[1]);
    std::vector<V> axes{na,nb};
    for(auto x:ea)for(auto y:eb)axes.push_back(cross(x,y));
    // Coplanar triangles also need in-plane axes. Any finite axis is legitimate
    // for a strict separating projection, even if its construction is rounded.
    for(auto e:ea){axes.push_back(cross(na,e));axes.push_back(cross(nb,e));}
    for(auto e:eb){axes.push_back(cross(na,e));axes.push_back(cross(nb,e));}
    for(auto axis:axes)if(strictSeparation(a,b,axis))return true;
    std::vector<V> shared;
    for(auto p:a.p)if(std::find(b.p.begin(),b.p.end(),p)!=b.p.end())shared.push_back(p);
    if(shared.size()==3) {
        // Explicit opposite-winding SOURCE faces only. Never exempt a simplified
        // face merely because an unrelated original contact exists in the asset.
        if(!a.leaf || !b.leaf)return false;
        for(unsigned k=0;k<3;++k)if(a.p[0]==b.p[k] && a.p[1]==b.p[(k+2)%3] && a.p[2]==b.p[(k+1)%3])return true;
        return false;
    }
    if(shared.size()==1) {
        V sum;for(unsigned k=0;k<3;++k)sum[k]=na[k]+nb[k];
        for(const auto* t:{&a,&b})for(auto p:t->p)if(p!=shared[0])for(auto w:{na,nb,sum}) {
            std::array<V,1> zero{p};
            if(contactPlane(a,b,shared[0],cross(difference(p,shared[0]),exact(normalized(w))),shared,zero))return true;
        }
        V centers{};for(unsigned k=0;k<3;++k)for(unsigned d=0;d<3;++d)centers[d]+=a.p[k][d]-b.p[k][d];
        axes.push_back(centers);
        for(auto axis:axes)if(contactPlane(a,b,shared[0],exact(normalized(axis)),shared))return true;
        const auto direction=normalized(centers);
        for(auto axis:axes)for(double amount:{-.5,-.125,.125,.5}) {
            axis=normalized(axis);V shifted;
            for(unsigned k=0;k<3;++k)shifted[k]=axis[k]+amount*direction[k];
            if(contactPlane(a,b,shared[0],exact(normalized(shifted)),shared))return true;
        }
    } else if(shared.size()==2) {
        auto protectedFeature=[&](const Triangle& t){
            for(unsigned k=0;k<3;++k)if((t.p[k]==shared[0] && t.p[(k+1)%3]==shared[1]) ||
                (t.p[k]==shared[1] && t.p[(k+1)%3]==shared[0]))return t.protectedEdge[k] || a.bundle==b.bundle || (a.leaf && b.leaf);
            return false;};
        if(!protectedFeature(a) || !protectedFeature(b))return false;
        V sum;for(unsigned k=0;k<3;++k)sum[k]=na[k]+nb[k];
        for(auto w:{na,nb,sum}) {
            // The exact plane contains the two shared endpoints. Treating those
            // structural zeroes as zero is algebra, not an epsilon decision.
            auto axis=cross(difference(shared[1],shared[0]),exact(normalized(w)));
            if(contactPlane(a,b,shared[0],axis,shared))return true;
        }
        // Unequal-area/obtuse source faces need not have a separating bisector
        // at the unweighted normal sum. These are candidate directions only:
        // every accepted contact still requires the same interval certificate.
        const auto an=normalized(na),bn=normalized(nb);
        for(double weight:{.125,.25,.5,2.,4.,8.}){
            V w;for(unsigned k=0;k<3;++k)w[k]=weight*an[k]+bn[k];
            auto axis=cross(difference(shared[1],shared[0]),exact(normalized(w)));
            if(contactPlane(a,b,shared[0],axis,shared))return true;
        }
    }
    return false; // intersection OR insufficient numerical/contact evidence
}
void requireSafe(const Triangle& a,const Triangle& b) {
    if(safe(a,b))return;
    std::ostringstream s;s<<"unsafe or indeterminate cross-region contact bundles="<<a.bundle<<','<<b.bundle;
    for(const auto* t:{&a,&b}){s<<" [";for(auto p:t->p)s<<p[0]<<','<<p[1]<<','<<p[2]<<';';s<<']';}
    throw std::runtime_error(s.str());
}
struct Node { Bounds box; I begin,end,left=0,right=0; };
struct StatisticsSink {GlobalStatistics* output;const GlobalStatistics& value;~StatisticsSink(){if(output)*output=value;}};
struct Bvh {
    std::vector<Triangle> triangles;
    std::vector<I> order;
    std::vector<Node> nodes;
    explicit Bvh(std::vector<Triangle> data):triangles(std::move(data)),order(triangles.size()) {
        std::iota(order.begin(),order.end(),0);if(!order.empty())build(0,I(order.size()));
    }
    I build(I begin,I end) {
        Node n;n.begin=begin;n.end=end;n.box=triangles[order[begin]].box;
        for(I i=begin+1;i<end;++i)n.box=combine(n.box,triangles[order[i]].box);
        I id=I(nodes.size());nodes.push_back(n);
        if(end-begin>8) {
            unsigned axis=0;for(unsigned k=1;k<3;++k)if(n.box.maximum[k]-n.box.minimum[k]>n.box.maximum[axis]-n.box.minimum[axis])axis=k;
            std::sort(order.begin()+begin,order.begin()+end,[&](I a,I b){
                auto ca=triangles[a].box.minimum[axis]+triangles[a].box.maximum[axis],cb=triangles[b].box.minimum[axis]+triangles[b].box.maximum[axis];
                return ca<cb || (ca==cb && a<b);});
            I middle=begin+(end-begin)/2;auto left=build(begin,middle),right=build(middle,end);nodes[id].left=left;nodes[id].right=right;
        }return id;
    }
    template<class F> void query(const Bounds& box,GlobalStatistics& stats,std::uint64_t budget,CancellationToken cancel,F&& f)const {
        if(nodes.empty())return;
        std::vector<I> stack{0};
        while(!stack.empty()) {
            check(++stats.nodes<=budget,"global validation work budget exceeded");
            if((stats.nodes&1023)==0)check(!cancel.IsCancellationRequested(),"global validation canceled");
            const auto& n=nodes[stack.back()];stack.pop_back();if(!overlaps(box,n.box))continue;
            if(n.right){stack.push_back(n.right);stack.push_back(n.left);}
            else for(I i=n.begin;i<n.end;++i)f(order[i]);
        }
    }
};
std::vector<Triangle> all(const Hierarchy& h) {
    std::vector<Triangle> tris;
    std::uint64_t count=0;for(const auto& c:h.clusters)count+=c.triangles.size()/3;
    check(count<=h.settings.maxGlobalTriangles,"global triangle budget exceeded");
    tris.reserve(std::size_t(count));
    for(I i=0;i<h.bundles.size();++i){auto data=expanded(h,h.bundles[i]);append(tris,h,data,i,h.bundles[i].children.empty());}
    return tris;
}
}
void ValidateCandidateGlobal(const Hierarchy& h,std::span<const I> data,std::span<const I> children,CancellationToken cancel,GlobalStatistics* out) {
    std::vector<bool> excluded(h.bundles.size());std::vector<I> pending(children.begin(),children.end());
    while(!pending.empty()){auto id=pending.back();pending.pop_back();check(id<h.bundles.size(),"invalid candidate child");
        if(excluded[id])continue;excluded[id]=true;for(auto c:h.bundles[id].children){check(c<id,"cyclic child");pending.push_back(c);}}
    // Also compare against source regions not cooked yet: primitive/component
    // traversal order cannot hide a later obstacle from an earlier candidate.
    std::set<std::array<I,3>> replaced;
    for(I i=0;i<h.bundles.size();++i)if(excluded[i] && h.bundles[i].children.empty()){
        auto source=expanded(h,h.bundles[i]);
        for(std::size_t t=0;t<source.size();t+=3){std::array<I,3> key{source[t],source[t+1],source[t+2]};std::sort(key.begin(),key.end());replaced.insert(key);}
    }
    auto existing=all(h);
    for(std::size_t t=0;t<h.fallback.indices.size();t+=3) {
        std::array<I,3> key{h.fallback.indices[t],h.fallback.indices[t+1],h.fallback.indices[t+2]};std::sort(key.begin(),key.end());
        if(replaced.contains(key))continue;
        check(existing.size()<h.settings.maxGlobalTriangles,"global triangle budget exceeded");
        append(existing,h,std::span(h.fallback.indices).subspan(t,3),I(-1),true);
    }
    Bvh index(std::move(existing));std::vector<Triangle> candidate;append(candidate,h,data,I(h.bundles.size()),false);
    GlobalStatistics stats;StatisticsSink sink{out,stats};
    for(const auto& t:candidate)index.query(t.box,stats,h.settings.candidateWorkBudget,cancel,[&](I id){
        const auto& other=index.triangles[id];if(other.bundle<excluded.size() && excluded[other.bundle])return;
        check(++stats.pairs<=h.settings.candidateWorkBudget,"global pair budget exceeded");
        requireSafe(t,other);});
}
void ValidateSourceGlobal(const Hierarchy& h,CancellationToken cancel) {
    check(h.fallback.indices.size()/3<=h.settings.maxGlobalTriangles,"source triangle budget exceeded");
    std::vector<Triangle> data;append(data,h,h.fallback.indices,0,true);Bvh index(std::move(data));GlobalStatistics stats;
    for(I i=0;i<index.triangles.size();++i)index.query(index.triangles[i].box,stats,h.settings.globalWorkBudget,cancel,[&](I j){
        if(j<=i)return;check(++stats.pairs<=h.settings.globalWorkBudget,"source pair budget exceeded");requireSafe(index.triangles[i],index.triangles[j]);});
}
void ValidateGlobal(const Hierarchy& h,CancellationToken cancel,GlobalStatistics* out) {
    check(std::numeric_limits<double>::is_iec559,"IEEE binary64 required for geometry predicates");
    Bvh index(all(h));std::vector<I> parent(h.bundles.size(),I(-1));
    for(I i=0;i<h.bundles.size();++i)for(auto child:h.bundles[i].children){check(child<i && parent[child]==I(-1),"invalid ownership");parent[child]=i;}
    auto ancestor=[&](I a,I b){for(unsigned level=0;b!=I(-1);++level){check(level<=h.settings.maxLevels,"global hierarchy depth exceeded");if(a==b)return true;b=parent[b];}return false;};
    GlobalStatistics stats;StatisticsSink sink{out,stats};
    for(I i=0;i<index.triangles.size();++i) {
        const auto& a=index.triangles[i];index.query(a.box,stats,h.settings.globalWorkBudget,cancel,[&](I j){
            if(j<=i)return;const auto& b=index.triangles[j];
            // Leaves are exact validated source; each parent is independently
            // checked as an embedded graph patch by ValidateHierarchy.
            if(a.bundle==b.bundle)return;
            if(a.bundle!=b.bundle && (ancestor(a.bundle,b.bundle) || ancestor(b.bundle,a.bundle)))return;
            check(++stats.pairs<=h.settings.globalWorkBudget,"global pair budget exceeded");
            requireSafe(a,b);});
    }
}
}
