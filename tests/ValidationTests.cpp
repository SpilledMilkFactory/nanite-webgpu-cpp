// Original mathematical fixtures, qualification only; no third-party artwork.
#include "nanite_webgpu/SurfaceValidation.h"
#include "nanite_webgpu/GlobalValidation.h"
#include "nanite_webgpu/GeometryArtifact.h"
#include <chrono>
#include <fstream>
#include <random>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace nanite_webgpu;
using namespace nanite_webgpu::cpu;
using nanite_webgpu::math::Vec3;
namespace {
using I=std::uint32_t;
void check(bool v,const char* why) { if(!v) throw std::runtime_error(why); }
template<class F> void rejects(const char* name,F function) {
    try { function(); } catch(const std::exception& e) {
        std::cout<<"rejected "<<name<<": "<<e.what()<<'\n'; return;
    }
    throw std::runtime_error(std::string("corruption accepted: ")+name);
}
Mesh grid(unsigned n,bool hole=false,bool thin=false) {
    Mesh m;
    for(unsigned y=0;y<=n;++y) for(unsigned x=0;x<=n;++x) {
        float a=2.f*x/n-1,b=2.f*y/n-1;
        Vertex v; v.position={float(x)/n*(thin?1:100),float(y)/n*(thin?1.f/1024:100),thin?0:(a*a+b*b)/4};
        const float dx=thin?0:a/100,dy=thin?0:b/100;
        v.normal=Vec3{-dx,-dy,1}*(1.f/std::sqrt(dx*dx+dy*dy+1));v.uv={float(x)/n,float(y)/n};v.uv1={1-v.uv.y,v.uv.x};
        const float tangentLength=std::sqrt(1+dx*dx);
        v.hasTexCoord1=true;v.hasTangent=true;v.tangent={1/tangentLength,0,dx/tangentLength,1};m.vertices.push_back(v);
    }
    for(unsigned y=0;y<n;++y) for(unsigned x=0;x<n;++x) {
        if(hole && x>=12 && x<=19 && y>=12 && y<=19) continue;
        I a=y*(n+1)+x,b=a+1,c=a+n+1,d=c+1;
        m.indices.insert(m.indices.end(),{a,b,d,a,d,c});
    }
    m.primitives.push_back({0,I(m.indices.size()),7}); return m;
}
Mesh sphere(unsigned n,bool hard=false) {
    auto face=grid(n); Mesh m;
    const int axes[6][9]={{1,0,0,0,1,0,0,0,1},{-1,0,0,0,-1,0,0,0,1},
        {0,1,0,-1,0,0,0,0,1},{0,-1,0,1,0,0,0,0,1},
        {0,0,1,1,0,0,0,1,0},{0,0,-1,-1,0,0,0,1,0}};
    unsigned f=0;
    for(const auto& axis:axes) {
        I base=I(m.vertices.size());
        for(auto v:face.vertices) {
            float a=2*v.uv.x-1,b=2*v.uv.y-1;
            v.position={axis[0]+a*axis[3]+b*axis[6],axis[1]+a*axis[4]+b*axis[7],axis[2]+a*axis[5]+b*axis[8]};
            if(!hard) v.position=v.position*(1.f/std::sqrt(v.position.x*v.position.x+v.position.y*v.position.y+v.position.z*v.position.z));
            v.normal=hard?Vec3{float(axis[0]),float(axis[1]),float(axis[2])}:v.position;
            Vec3 tangent{float(axis[3]),float(axis[4]),float(axis[5])};
            const auto projection=tangent.x*v.normal.x+tangent.y*v.normal.y+tangent.z*v.normal.z;
            tangent=tangent-v.normal*projection;
            tangent=tangent*(1.f/std::sqrt(tangent.x*tangent.x+tangent.y*tangent.y+tangent.z*tangent.z));
            if(f%2){v.uv.x=1-v.uv.x;tangent=tangent*-1;}
            v.tangent={tangent.x,tangent.y,tangent.z,f%2?-1.f:1.f};
            if(f%2)v.uv1={1-v.uv.y,v.uv.x};
            m.vertices.push_back(v);
        }
        for(auto id:face.indices) m.indices.push_back(base+id);
        ++f;
    }
    m.primitives.push_back({0,I(m.indices.size()),7}); return m;
}
void positive(const char* name,Mesh m,bool reduction) {
    auto result=CookMesh(m); check(bool(result),result.error.c_str());
    ValidateHierarchy(*result.hierarchy);
    unsigned leaves=0,parents=0; std::size_t coarse=0;
    for(const auto& b:result.hierarchy->bundles) { leaves+=b.children.empty(); parents+=!b.children.empty(); }
    for(auto root:result.hierarchy->roots) for(auto cluster:result.hierarchy->bundles[root].clusters)
        coarse+=result.hierarchy->clusters[cluster].triangles.size()/3;
    check(!reduction || (parents && coarse<m.indices.size()/3),"valid fixture failed nontrivial simplification");
    std::cout<<"accepted "<<name<<" source="<<m.indices.size()/3<<" coarse="<<coarse<<" leaves="<<leaves
        <<" parents="<<parents<<" roots="<<result.hierarchy->roots.size()<<" rejected_candidates="<<result.measurements.rejectedGroups<<'\n';
}
}

void RunSurfaceValidationTests() {
    positive("F01_closed_curved",sphere(16),true);
    positive("F02_continuous",grid(32),true);
    positive("F05_open_hole",grid(32,true),true);
    positive("F05_thin",grid(32,false,true),true);
    positive("F04_hard_seamed_faces_UV1_tangent",sphere(16,true),true);
    auto materials=grid(32); materials.primitives.clear();
    for(I i=0;i<4;++i) materials.primitives.push_back({i*1536,1536,std::array<int,4>{7,2,7,-1}[i]});
    positive("F03_material_domains",materials,true);
    for(unsigned rotation=0;rotation<3;++rotation) {
        auto m=grid(32);
        for(auto& v:m.vertices) {
            const auto p=v.position;
            v.position=rotation==0?Vec3{p.z,p.x,p.y}:rotation==1?Vec3{p.y,p.z,p.x}:Vec3{-p.x,p.y,p.z};
        }
        if(rotation==2) for(std::size_t i=0;i<m.indices.size();i+=3) std::swap(m.indices[i],m.indices[i+1]);
        positive("rotated_or_reflected_surface",m,true);
    }
    auto disconnected=grid(16),second=disconnected;
    for(auto& v:second.vertices) v.position.x+=150;
    I base=I(disconnected.vertices.size());
    disconnected.vertices.insert(disconnected.vertices.end(),second.vertices.begin(),second.vertices.end());
    for(auto id:second.indices) disconnected.indices.push_back(base+id);
    disconnected.primitives[0].indexCount=I(disconnected.indices.size());
    positive("disconnected_open_components",disconnected,true);
    auto tiny=grid(16);base=I(tiny.vertices.size());
    for(auto p:std::array<Vec3,4>{{{120,0,0},{121,0,0},{120,1,0},{120,0,1}}}){Vertex v;v.position=p;v.normal={0,0,1};tiny.vertices.push_back(v);}
    for(auto i:{0u,2u,1u,0u,1u,3u,1u,2u,3u,2u,0u,3u})tiny.indices.push_back(base+i);
    tiny.primitives[0].indexCount=I(tiny.indices.size());positive("tiny_disconnected_tetrahedron_not_pruned",tiny,true);
    // Explicit opposite-winding render-vertex domains; retain both coincident sides.
    auto two=grid(1),back=two;
    base=I(two.vertices.size());
    for(auto& v:back.vertices) v.normal={0,0,-1};
    two.vertices.insert(two.vertices.end(),back.vertices.begin(),back.vertices.end());
    for(std::size_t i=0;i<back.indices.size();i+=3) two.indices.insert(two.indices.end(),
        {base+back.indices[i+1],base+back.indices[i],base+back.indices[i+2]});
    two.primitives[0].indexCount=I(two.indices.size()); positive("deliberately_two_sided_plate",two,false);

    // A 3D tent patch has a valid 4->2 replacement. Its normal is derived locally.
    Mesh tent;
    for(auto p:std::array<Vec3,5>{{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0},{0,0,1}}}) {
        Vertex v; v.position=p; tent.vertices.push_back(v);
    }
    const std::vector<I> fine{0,1,4,1,2,4,2,3,4,3,0,4},coarse{0,1,2,0,2,3};
    ValidateReplacementSurface(tent,fine,coarse);
    rejects("reversed_winding",[&]{auto bad=coarse;std::swap(bad[0],bad[1]);ValidateReplacementSurface(tent,fine,bad);});
    rejects("collapse",[&]{auto bad=coarse;bad[0]=bad[1];ValidateReplacementSurface(tent,fine,bad);});
    rejects("missing_surface",[&]{auto bad=coarse;bad.resize(3);ValidateReplacementSurface(tent,fine,bad);});
    rejects("duplicate_surface",[&]{auto bad=coarse;bad.insert(bad.end(),coarse.begin(),coarse.end());ValidateReplacementSurface(tent,fine,bad);});
    rejects("nested_duplicate_component",[&]{auto bad=coarse;bad.insert(bad.end(),fine.begin(),fine.end());ValidateReplacementSurface(tent,fine,bad);});
    rejects("nonfinite",[&]{auto m=tent;m.vertices[0].position.x=std::numeric_limits<float>::quiet_NaN();ValidateReplacementSurface(m,fine,coarse);});
    // New source ID at the same position but a different UV/tangent is NOT a
    // permitted replacement for a source vertex. Geometry alone would miss it.
    auto attrs=tent; attrs.vertices.push_back(tent.vertices[0]); attrs.vertices.back().uv1={.3f,.4f}; attrs.vertices.back().tangent.w=-1;
    rejects("foreign_UV_tangent_vertex",[&]{auto bad=coarse;bad[0]=5;ValidateReplacementSurface(attrs,fine,bad);});
    auto unit=grid(8);
    rejects("other_interior_foldover",[&]{auto bad=unit.indices;for(auto& i:bad) { if(i==10)i=70;else if(i==70)i=10; }
        ValidateReplacementSurface(unit,unit.indices,bad);});
    rejects("crossing_edges",[&]{const std::vector<I> crossed{0,1,3,1,2,0};ValidateReplacementSurface(tent,fine,crossed);});
    Mesh overlap;
    for(auto p:std::array<Vec3,6>{{{-1,0,0},{1,0,0},{0,2,0},{-1,1,0},{0,-1,0},{1,1,0}}}) {
        Vertex v;v.position=p;overlap.vertices.push_back(v);
    }
    const std::vector<I> independentTriangles{0,1,2,3,4,5};
    rejects("nonincident_edge_intersection",[&]{ValidateReplacementSurface(overlap,independentTriangles,independentTriangles);});
    for(I id=3;id<6;++id) overlap.vertices[id].position={float(id-3)*.1f-.1f,.5f+(id==4?.1f:0),0};
    // Restore CCW orientation for the small, completely nested component.
    const std::vector<I> nested{0,1,2,3,5,4};
    rejects("nested_component_overlap",[&]{ValidateReplacementSurface(overlap,nested,nested);});
    for(I id=3;id<6;++id) overlap.vertices[id].position.x+=10;
    ValidateReplacementSurface(overlap,nested,nested);
    rejects("component_removal",[&]{const std::vector<I> missing{0,1,2};ValidateReplacementSurface(overlap,nested,missing);});
    rejects("component_merge",[&]{auto bad=nested;bad.insert(bad.end(),{1,3,4});ValidateReplacementSurface(overlap,nested,bad);});
    auto skinny=tent;skinny.vertices[2].position={1,1e-20f,0};skinny.vertices[0].position={0,0,0};skinny.vertices[1].position={1,0,0};
    rejects("numerically_collapsed_triangle",[&]{const std::vector<I> one{0,1,2};ValidateReplacementSurface(skinny,one,one);});
    auto hierarchy=CookMesh(grid(32)); check(bool(hierarchy),hierarchy.error.c_str());
    rejects("material_domain",[&]{auto h=*hierarchy.hierarchy;h.clusters.back().primitive=1;ValidateHierarchy(h);});
    rejects("wrong_replacement_membership",[&]{auto h=*hierarchy.hierarchy;auto& b=h.bundles[h.roots[0]];b.children.pop_back();ValidateHierarchy(h);});
    rejects("invalid_reference",[&]{auto h=*hierarchy.hierarchy;h.bundles.back().children[0]=I(h.bundles.size());ValidateHierarchy(h);});
    Settings limited;limited.candidateWorkBudget=1;
    auto retained=CookMesh(grid(16),limited);
    check(bool(retained) && retained.measurements.rejectedGroups>0,"candidate budget aborted cook instead of retaining children");
    ValidateHierarchy(*retained.hierarchy);
    {
        auto input=grid(64);CancellationSource cancellation;Result canceled;std::atomic<bool> started=false;
        std::jthread worker([&]{started=true;canceled=CookMesh(input,{},cancellation.Token());});
        while(!started.load())std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));const auto begin=std::chrono::steady_clock::now();cancellation.Cancel();worker.join();
        check(!canceled && canceled.error.find("canceled")!=std::string::npos,"running cook failed to cancel safely");
        std::cout<<"{\"running_cook_cancellation_ms\":"<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<"}\n";
    }
}

void RunCrossRegionGate() {
    Hierarchy h;
    for(auto p:std::array<Vec3,8>{{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0},{0,0,1},
        {.125f,-.125f,-.25f},{.125f,.125f,-.25f},{.125f,0,.25f}}}) {
        Vertex v;v.position=p;h.fallback.vertices.push_back(v);
    }
    const std::vector<I> fine{0,1,4,1,2,4,2,3,4,3,0,4},coarse{0,1,2,0,2,3};
    h.fallback.indices=fine;
    h.fallback.indices.insert(h.fallback.indices.end(),{5,6,7});
    h.fallback.primitives={{0,12,7},{12,3,2}};
    const Bounds enclosure{{-1,-1,-.25},{1,1,1}};
    auto add=[&](std::vector<I> data,I primitive) {
        Cluster c; c.primitive=primitive;c.bounds=enclosure;
        for(auto id:data) {
            auto it=std::find(c.vertices.begin(),c.vertices.end(),id);
            if(it==c.vertices.end()) {c.triangles.push_back(std::uint8_t(c.vertices.size()));c.vertices.push_back(id);}
            else c.triangles.push_back(std::uint8_t(it-c.vertices.begin()));
        }
        h.clusters.push_back(std::move(c));
    };
    add(fine,0);add({5,6,7},1);
    Bundle a;a.primitive=0;a.clusters={0};a.bounds=enclosure;
    Bundle b;b.primitive=1;b.clusters={1};b.bounds=enclosure;
    h.bundles={a,b};h.roots={0,1};
    ValidateHierarchy(h); // Unmodified, two disjoint source components.
    ValidateReplacementSurface(h.fallback,fine,coarse); // Valid IN ISOLATION.
    const auto tentError=ConservativeReplacementError(h.fallback,fine,coarse);
    check(tentError>=1 && tentError<1.000001,"analytic tent deviation bound is not conservative/useful");
    const std::array<I,1> children{0};
    rejects("unsafe candidate admission",[&]{ValidateCandidateGlobal(h,coarse,children);});
    // Analytic control, not a heuristic 3D intersection detector: the tent is
    // z=1-max(abs(x),abs(y)). On the obstacle's projected footprint its z>=.875,
    // while the obstacle has z<=.25. They are initially strictly disjoint.
    // After replacement the tent is z=0; obstacle intersects it on the segment
    // x=.125, y in [-.0625,.0625], z=0, inside the first coarse triangle.
    check(1-.125f>.25f,"source separation control failed");
    // Serialize a safe identity replacement, then replace only its triangle
    // payload with the unsafe planar parent. Recompute integrity metadata: the
    // reader must reject on geometry, not on a stale checksum.
    add(fine,0);
    Bundle identity;identity.primitive=0;identity.level=1;identity.clusters={2};identity.children={0};
    identity.bounds=enclosure;identity.positionalBound=10;
    h.bundles.push_back(identity);h.roots={2,1};
    auto artifact=SerializeArtifact(SourceInfo{},h);
    (void)ReadArtifact(artifact);
    auto get=[&](std::size_t p,unsigned n){std::uint64_t v=0;for(unsigned i=0;i<n;++i)v|=std::uint64_t(std::to_integer<unsigned>(artifact.at(p+i)))<<(8*i);return v;};
    auto put=[&](std::size_t p,std::uint64_t v,unsigned n){for(unsigned i=0;i<n;++i)artifact.at(p+i)=std::byte((v>>(8*i))&255);};
    std::size_t cursor=get(160,8)+4;
    for(unsigned c=0;c<3;++c){cursor+=4;auto n=get(cursor,4);cursor+=4+n*4;auto count=get(cursor,4);
        if(c==2){check(count==12,"identity triangle payload");put(cursor,6,4);cursor+=4;
            const std::array<unsigned,6> indices{0,1,3,0,3,4};
            for(unsigned i=0;i<6;++i)artifact[cursor+i]=std::byte(indices[i]);
            artifact.erase(artifact.begin()+cursor+6,artifact.begin()+cursor+12);break;}
        cursor+=4+count+48;
    }
    put(24,artifact.size(),8);put(168,get(168,8)-6,8);put(184,get(184,8)-6,8);
    auto digest=Sha256(std::span(artifact).subspan(200));for(unsigned i=0;i<32;++i)artifact[72+i]=std::byte(digest[i]);
    rejects("recomputed_checksum_cross_region",[&]{(void)ReadArtifact(artifact);});
    h.bundles.pop_back();h.clusters.pop_back();h.roots={0,1};
    add(coarse,0);
    Bundle parent;parent.primitive=0;parent.level=1;parent.clusters={2};parent.children={0};
    parent.bounds=enclosure;parent.positionalBound=10;
    h.bundles.push_back(parent);h.roots={2,1};
    std::cout<<"{\"gate\":\"cross_region_intersection\",\"source_separated\":true,"
        "\"local_replacement_valid\":true,\"coarse_cut_has_new_intersection\":true}\n";
    rejects("new cross-region intersection",[&]{ValidateHierarchy(h);});
    // Repeat the same genuinely unsafe 3D configuration in different axes,
    // including a reflection. No world-up normal or fixed coordinates qualify it.
    for(unsigned rotation=0;rotation<3;++rotation){auto rotated=h;
        for(auto& v:rotated.fallback.vertices){auto p=v.position;v.position={p.z,p.x,-p.y};}
        const Bounds wide{{-2,-2,-2},{2,2,2}};for(auto& c:rotated.clusters)c.bounds=wide;for(auto& b:rotated.bundles)b.bounds=wide;
        rejects("rotated cross-region parent",[&]{ValidateHierarchy(rotated);});
        h=std::move(rotated);
    }
    // Two independently safe parents can conflict ONLY when both are coarse.
    // Opposite quad diagonals interpolate opposite saddle extrema. Fine fans
    // separate the sheets; both parent-vs-unrelated-fine controls are safe.
    Hierarchy pair;
    const std::array<Vec3,5> xy{{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0},{0,0,0}}};
    for(unsigned sheet=0;sheet<2;++sheet)for(unsigned i=0;i<5;++i){Vertex v;v.position=xy[i];
        v.position.z=i==4?(sheet?1.f:0.f):(i%2?(sheet?.1f:-.1f):(sheet?1.1f:.9f));pair.fallback.vertices.push_back(v);}
    const std::vector<I> fanA{0,1,4,1,2,4,2,3,4,3,0,4},fanB{5,6,9,6,7,9,7,8,9,8,5,9};
    const std::vector<I> parentA{0,1,2,0,2,3},parentB{5,6,8,6,7,8};
    pair.fallback.indices=fanA;pair.fallback.indices.insert(pair.fallback.indices.end(),fanB.begin(),fanB.end());
    pair.fallback.primitives={{0,12,7},{12,12,2}};
    auto appendPair=[&](const std::vector<I>& indices,I primitive,std::vector<I> children){
        Cluster c;c.primitive=primitive;c.bounds={{-2,-2,-2},{2,2,2}};
        for(auto v:indices){auto it=std::find(c.vertices.begin(),c.vertices.end(),v);if(it==c.vertices.end()){c.triangles.push_back(std::uint8_t(c.vertices.size()));c.vertices.push_back(v);}else c.triangles.push_back(std::uint8_t(it-c.vertices.begin()));}
        Bundle b;b.primitive=primitive;b.level=children.empty()?0:1;b.bounds=c.bounds;b.positionalBound=children.empty()?0:10;
        b.clusters={I(pair.clusters.size())};b.children=std::move(children);pair.clusters.push_back(std::move(c));pair.bundles.push_back(std::move(b));
    };
    appendPair(fanA,0,{});appendPair(fanB,1,{});pair.roots={0,1};ValidateHierarchy(pair);
    const std::array<I,1> childA{0},childB{1};
    ValidateReplacementSurface(pair.fallback,fanA,parentA);ValidateReplacementSurface(pair.fallback,fanB,parentB);
    ValidateCandidateGlobal(pair,parentA,childA);ValidateCandidateGlobal(pair,parentB,childB);
    appendPair(parentA,0,{0});pair.roots={2,1};ValidateHierarchy(pair);
    rejects("parent-parent candidate conflict",[&]{ValidateCandidateGlobal(pair,parentB,childB);});
    appendPair(parentB,1,{1});pair.roots={2,3};
    rejects("coarse-coarse conflict absent in both mixed cuts",[&]{ValidateHierarchy(pair);});
    std::cout<<"{\"gate\":\"parent_parent\",\"both_parent_fine_controls\":\"passed\",\"coexisting_parents\":\"rejected\"}\n";
}

namespace {
using D=std::array<double,3>;
D minus(D a,D b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
double dot3(D a,D b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
D at(const Mesh& m,I id){auto p=m.vertices.at(id).position;return {p.x,p.y,p.z};}
double distanceSquared(D p,D a,D b,D c){
    auto ab=minus(b,a),ac=minus(c,a),ap=minus(p,a);auto d1=dot3(ab,ap),d2=dot3(ac,ap);
    if(d1<=0 && d2<=0)return dot3(ap,ap);
    auto bp=minus(p,b);auto d3=dot3(ab,bp),d4=dot3(ac,bp);if(d3>=0 && d4<=d3)return dot3(bp,bp);
    auto vc=d1*d4-d3*d2;
    auto projected=[&](D origin,D u,double s,D v={},double t=0.){for(unsigned k=0;k<3;++k)origin[k]+=u[k]*s+v[k]*t;auto delta=minus(p,origin);return dot3(delta,delta);};
    if(vc<=0 && d1>=0 && d3<=0)return projected(a,ab,d1/(d1-d3));
    auto cp=minus(p,c);auto d5=dot3(ab,cp),d6=dot3(ac,cp);if(d6>=0 && d5<=d6)return dot3(cp,cp);
    auto vb=d5*d2-d1*d6;if(vb<=0 && d2>=0 && d6<=0)return projected(a,ac,d2/(d2-d6));
    auto va=d3*d6-d5*d4;if(va<=0 && d4>=d3 && d5>=d6)return projected(b,minus(c,b),(d4-d3)/((d4-d3)+(d5-d6)));
    double denominator=1/(va+vb+vc);return projected(a,ab,vb*denominator,ac,vc*denominator);
}
// Independent point-to-triangle samples, NOT a continuous-surface proof.
double sampledDeviation(const Hierarchy& h){
    std::vector<I> coarse;for(auto r:h.roots)for(auto c:h.bundles[r].clusters)for(auto local:h.clusters[c].triangles)coarse.push_back(h.clusters[c].vertices[local]);
    auto nearest=[&](D p,const std::vector<I>& triangles){double result=INFINITY;for(std::size_t i=0;i<triangles.size();i+=3)
        result=std::min(result,distanceSquared(p,at(h.fallback,triangles[i]),at(h.fallback,triangles[i+1]),at(h.fallback,triangles[i+2])));return result;};
    double maximum=0;auto vertices=h.fallback.indices;std::sort(vertices.begin(),vertices.end());vertices.erase(std::unique(vertices.begin(),vertices.end()),vertices.end());
    for(auto v:vertices)maximum=std::max(maximum,nearest(at(h.fallback,v),coarse));
    for(std::size_t i=0;i<coarse.size();i+=3){auto a=at(h.fallback,coarse[i]),b=at(h.fallback,coarse[i+1]),c=at(h.fallback,coarse[i+2]);D p;
        for(unsigned k=0;k<3;++k)p[k]=(a[k]+b[k]+c[k])/3;maximum=std::max(maximum,nearest(p,h.fallback.indices));}
    return std::sqrt(maximum);
}
}
void RunDefaultMatrix() {
    for(auto limits:{std::pair{32u,60u},std::pair{64u,124u},std::pair{128u,252u}})
        for(unsigned fixture=0;fixture<6;++fixture) {
            auto m=fixture==0?sphere(16):fixture==1?grid(32):fixture==2?grid(32,true):fixture==3?grid(32,false,true):fixture==4?sphere(16,true):grid(32);
            if(fixture==5){m.primitives.clear();for(I i=0;i<4;++i)m.primitives.push_back({i*1536,1536,std::array<int,4>{7,2,7,-1}[i]});}
            Settings settings;settings.maxVertices=limits.first;settings.maxTriangles=limits.second;
            auto start=std::chrono::steady_clock::now();auto r=CookMesh(m,settings);check(bool(r),r.error.c_str());
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            unsigned leaves=0,parents=0,depth=0;std::size_t coarse=0;double error=0;
            for(const auto& b:r.hierarchy->bundles){leaves+=b.children.empty();parents+=!b.children.empty();depth=std::max(depth,b.level);error=std::max(error,b.positionalBound);}
            for(auto root:r.hierarchy->roots)for(auto c:r.hierarchy->bundles[root].clusters)coarse+=r.hierarchy->clusters[c].triangles.size()/3;
            check(parents>0 && coarse<m.indices.size()/3,"matrix produced no useful simplified hierarchy");
            const double sampled=sampledDeviation(*r.hierarchy);
            check(sampled<=error+1e-9,"independent sample exceeds continuous certified error");
            std::cout<<"{\"fixture\":"<<fixture<<",\"vertices_per_cluster\":"<<limits.first<<",\"triangles_per_cluster\":"<<limits.second
                <<",\"source_triangles\":"<<m.indices.size()/3<<",\"coarse_triangles\":"<<coarse<<",\"leaves\":"<<leaves<<",\"parents\":"<<parents
                <<",\"roots\":"<<r.hierarchy->roots.size()<<",\"depth\":"<<depth<<",\"conservative_error\":"<<error<<",\"rejected_groups\":"<<r.measurements.rejectedGroups
                <<",\"independent_sample_max_distance\":"<<sampled<<",\"total_ms\":"<<ms<<",\"meshopt_payload_peak_bytes\":"<<r.measurements.thirdPartyPeakBytes<<",\"admission_bytes\":"<<r.measurements.plannedWorkingBytes
                <<",\"leaves_ms\":"<<r.measurements.leavesMs<<",\"partition_ms\":"<<r.measurements.partitionMs<<",\"simplify_prepare_ms\":"<<r.measurements.simplifyMs
                <<",\"source_validation_ms\":"<<r.measurements.sourceValidationMs<<",\"local_validation_ms\":"<<r.measurements.localValidationMs<<",\"cross_region_ms\":"<<r.measurements.crossRegionMs
                <<",\"error_ms\":"<<r.measurements.errorMs<<",\"parent_meshlets_ms\":"<<r.measurements.parentMeshletsMs<<",\"final_validation_ms\":"<<r.measurements.validationMs<<"}\n";
        }
}

void RunArtifactTests() {
    check(Hex(Sha256({}))=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","SHA-256 empty known answer");
    const std::string abc="abc";
    check(Hex(Sha256(std::as_bytes(std::span(abc.data(),abc.size()))))=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","SHA-256 abc known answer");
    const std::string thousand(1000,'a');
    check(Hex(Sha256(std::as_bytes(std::span(thousand.data(),thousand.size()))))=="41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3","SHA-256 multiblock known answer");
    auto input=grid(16);auto cooked=CookMesh(input);check(bool(cooked),cooked.error.c_str());SourceInfo info;
    Settings positiveZero,negativeZero;positiveZero.absoluteError=0.f;negativeZero.absoluteError=-0.f;
    check(CacheIdentity(info,input,positiveZero)==CacheIdentity(info,input,negativeZero),"semantically identical zero settings were not canonicalized");
    auto bytes=SerializeArtifact(info,*cooked.hierarchy);auto loaded=ReadArtifact(bytes);
    check(SerializeArtifact(loaded.source,*loaded.geometry)==bytes,"artifact roundtrip not byte-identical");
    auto checksum=[](std::vector<std::byte>& b){auto hash=Sha256(std::span(b).subspan(200));for(unsigned i=0;i<32;++i)b[72+i]=std::byte(hash[i]);};
    rejects("wrong_magic",[&]{auto b=bytes;b[0]=std::byte{};(void)ReadArtifact(b);});
    rejects("wrong_version",[&]{auto b=bytes;b[8]=std::byte{2};(void)ReadArtifact(b);});
    rejects("obsolete_layout",[&]{auto b=bytes;b[16]=std::byte{1};(void)ReadArtifact(b);});
    rejects("wrong_endian",[&]{auto b=bytes;b[20]=std::byte{};(void)ReadArtifact(b);});
    rejects("section_overflow",[&]{auto b=bytes;for(unsigned i=0;i<8;++i)b[112+i]=std::byte{255};(void)ReadArtifact(b);});
    rejects("truncation",[&]{auto b=bytes;b.resize(b.size()-1);(void)ReadArtifact(b);});
    rejects("checksum",[&]{auto b=bytes;b.back()^=std::byte{1};(void)ReadArtifact(b);});
    auto get=[](const std::vector<std::byte>& b,std::size_t p,unsigned n){std::uint64_t x=0;for(unsigned i=0;i<n;++i)x|=std::uint64_t(std::to_integer<unsigned>(b.at(p+i)))<<(8*i);return x;};
    auto put=[](std::vector<std::byte>& b,std::size_t p,std::uint64_t x,unsigned n){for(unsigned i=0;i<n;++i)b.at(p+i)=std::byte((x>>(8*i))&255);};
    std::size_t bundleCursor=get(bytes,184,8)+4;
    for(I id=0;id<cooked.hierarchy->bundles.size();++id){
        auto start=bundleCursor;bundleCursor+=8;auto clusters=get(bytes,bundleCursor,4);bundleCursor+=4+4*clusters;
        auto children=get(bytes,bundleCursor,4);auto childOffset=bundleCursor+4;bundleCursor+=4+4*children;
        auto errorOffset=bundleCursor+48;bundleCursor+=48+8+4;
        if(!children)continue;
        rejects("reader_understated_error",[&]{auto b=bytes;put(b,errorOffset,0,8);checksum(b);(void)ReadArtifact(b);});
        rejects("reader_nonfinite_error",[&]{auto b=bytes;put(b,errorOffset,0x7ff8000000000000ull,8);checksum(b);(void)ReadArtifact(b);});
        rejects("reader_cycle",[&]{auto b=bytes;put(b,childOffset,id,4);checksum(b);(void)ReadArtifact(b);});
        rejects("reader_level_overflow",[&]{auto b=bytes;put(b,start+4,UINT32_MAX,4);checksum(b);(void)ReadArtifact(b);});
        rejects("reader_bad_material",[&]{auto b=bytes;put(b,start,UINT32_MAX,4);checksum(b);(void)ReadArtifact(b);});
        break;
    }
    rejects("reader_allocation_declaration",[&]{auto b=bytes;put(b,get(bytes,160,8),UINT32_MAX,4);checksum(b);(void)ReadArtifact(b);});
    {
        std::size_t at=get(bytes,160,8)+4;
        bool exercised=false;
        for(const auto& c:cooked.hierarchy->clusters){at+=4;auto n=get(bytes,at,4);auto end=at+4+4*n;
            if(n<cooked.hierarchy->settings.maxVertices){auto b=bytes;put(b,at,n+1,4);b.insert(b.begin()+end,4,std::byte{255});
                put(b,24,b.size(),8);put(b,168,get(bytes,168,8)+4,8);put(b,184,get(bytes,184,8)+4,8);checksum(b);
                rejects("reader_ignored_unused_invalid_vertex",[&]{(void)ReadArtifact(b);});
                put(b,end,c.vertices[0],4);checksum(b);
                rejects("reader_unused_duplicate_vertex",[&]{(void)ReadArtifact(b);});exercised=true;break;}
            auto triangles=get(bytes,end,4);at=end+4+triangles+48;
        }
        check(exercised,"unused-reference corruption fixture not exercised");
    }
    auto bad=bytes;std::size_t cursor=get(bytes,160,8)+4; // cluster section
    const auto rootCluster=cooked.hierarchy->bundles[cooked.hierarchy->roots.front()].clusters.front();
    for(I id=0;;++id){cursor+=4;auto vertices=get(bytes,cursor,4);cursor+=4+vertices*4;auto triangles=get(bytes,cursor,4);cursor+=4;
        if(id==rootCluster){std::swap(bad[cursor+1],bad[cursor+2]);break;}cursor+=triangles+48;}
    checksum(bad);rejects("recomputed_checksum_foldover",[&]{(void)ReadArtifact(bad);});
    rejects("reader_byte_budget",[&]{(void)ReadArtifact(bytes,199);});
    rejects("reader_working_budget",[&]{(void)ReadArtifact(bytes,256ull<<20,1024);});
    {
        auto padded=*cooked.hierarchy;padded.fallback.vertices.resize(500000);
        // Valid referenced geometry plus many unused source vertices fits the
        // kernel estimate but not simultaneous serializer/identity copies.
        rejects("serialization_copy_admission",[&]{(void)SerializeArtifact(info,padded);});
        rejects("cache_identity_copy_admission",[&]{(void)CacheIdentity(info,padded.fallback,padded.settings);});
    }
    auto skin=input;skin.hasSkinAttributes=true;check(!CookMesh(skin),"zero-weight skin attributes accepted");
    auto morph=input;morph.hasMorphTargets=true;check(!CookMesh(morph),"zero-weight morph accepted");
}
int main(int argc,char**argv)try {
 check(argc==2,"expected surface, cross-region, defaults or artifact");
 const std::string mode=argv[1];
 if(mode=="surface")RunSurfaceValidationTests();
 else if(mode=="cross-region")RunCrossRegionGate();
 else if(mode=="defaults")RunDefaultMatrix();
 else if(mode=="artifact")RunArtifactTests();
 else throw std::runtime_error("unknown test mode");
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
