#include "nanite_webgpu/GeometryCook.h"
#include "nanite_webgpu/SurfaceValidation.h"
#include "nanite_webgpu/GlobalValidation.h"
#include <meshoptimizer.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#ifdef VG_QUALIFICATION_MORTON_CONTROL
#include "QualificationPartition.h"
#endif

namespace nanite_webgpu::cpu {
namespace {
using Index=std::uint32_t;
using Edge=std::pair<Index,Index>;
using Triangle=std::array<Index,3>;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point begin) { return std::chrono::duration<double,std::milli>(Clock::now()-begin).count(); }
struct StageTimer {double& destination;Clock::time_point begin=Clock::now();~StageTimer(){destination+=elapsed(begin);}};
void require(bool condition,const char* message) { if(!condition) throw std::runtime_error(message); }
void cancellation(CancellationToken token) { if(token.IsCancellationRequested()) throw std::runtime_error("geometry cook canceled"); }
// Process-global callbacks are installed once, before calling meshoptimizer, never per cook.
// All calls in this module are synchronous on the calling worker and use its TLS budget.
struct Budget { std::size_t current=0, peak=0, limit=0; };
thread_local Budget* activeBudget=nullptr;
void* allocate(std::size_t size) {
    require(activeBudget!=nullptr,"meshoptimizer call outside cook budget");
    if(size>activeBudget->limit || activeBudget->current>activeBudget->limit-size) throw std::bad_alloc();
    auto* p=static_cast<std::size_t*>(std::malloc(size+2*sizeof(std::size_t)));
    if(!p) throw std::bad_alloc();
    p[0]=size; activeBudget->current+=size;
    activeBudget->peak=std::max(activeBudget->peak,activeBudget->current); return p+2;
}
void deallocate(void* value) {
    if(value) { auto* p=static_cast<std::size_t*>(value)-2; activeBudget->current-=p[0]; std::free(p); }
}
struct BudgetScope {
    Budget* previous;
    explicit BudgetScope(Budget& budget):previous(activeBudget) {
        static std::once_flag initialized;
        std::call_once(initialized,[]{meshopt_setAllocator(allocate,deallocate);}); activeBudget=&budget;
    }
    ~BudgetScope() { activeBudget=previous; }
};
template<class M> std::array<double,3> position(const M& mesh,Index i) {
    require(i<mesh.vertices.size(),"invalid position index");const auto p=mesh.vertices[i].position; return {p.x,p.y,p.z};
}
Bounds bounds(const Mesh& mesh,const std::vector<Index>& indices) {
    require(!indices.empty(),"empty representation");
    Bounds b; b.minimum.fill(std::numeric_limits<double>::infinity());
    b.maximum.fill(-std::numeric_limits<double>::infinity());
    for(auto i:indices) { auto p=position(mesh,i);
        for(int k=0;k<3;++k) { b.minimum[k]=std::min(b.minimum[k],p[k]); b.maximum[k]=std::max(b.maximum[k],p[k]); }
    }
    return b;
}
Bounds merge(Bounds a,Bounds b) {
    for(int k=0;k<3;++k) { a.minimum[k]=std::min(a.minimum[k],b.minimum[k]); a.maximum[k]=std::max(a.maximum[k],b.maximum[k]); }
    return a;
}
bool encloses(Bounds a,Bounds b) {
    for(int k=0;k<3;++k) if(!std::isfinite(a.minimum[k]) || !std::isfinite(a.maximum[k]) ||
        a.minimum[k]>b.minimum[k] || a.maximum[k]<b.maximum[k]) return false;
    return true;
}
std::map<Edge,unsigned> edgeCounts(const std::vector<Index>& indices) {
    std::map<Edge,unsigned> result;
    for(std::size_t t=0;t<indices.size();t+=3) for(unsigned k=0;k<3;++k) {
        auto a=indices[t+k],b=indices[t+(k+1)%3];
        ++result[std::minmax(a,b)];
    }
    return result;
}
std::set<Edge> boundary(const std::vector<Index>& indices) {
    std::set<Edge> result;
    for(auto [e,count]:edgeCounts(indices)) if(count==1) result.insert(e);
    return result;
}
std::vector<Triangle> triangles(const std::vector<Index>& indices) {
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
std::vector<Index> indices(const Hierarchy& h,const Bundle& b) {
    std::vector<Index> result;
    for(auto id:b.clusters) {
        const auto& cluster=h.clusters.at(id);
        require(cluster.primitive==b.primitive,"cluster material/primitive mismatch");
        require(cluster.triangles.size()<=3ull*h.settings.maxGlobalTriangles-result.size(),"expanded bundle index budget exceeded");
        for(auto local:cluster.triangles) result.push_back(cluster.vertices.at(local));
    }
    return result;
}
void meshlets(Hierarchy& h,Bundle& b,const std::vector<Index>& input) {
    const auto& mesh=h.fallback; const auto& s=h.settings;
    auto maximum=meshopt_buildMeshletsBound(input.size(),s.maxVertices,s.maxTriangles);
    std::vector<meshopt_Meshlet> descriptors(maximum);
    std::vector<unsigned int> vertices(maximum*s.maxVertices);
    std::vector<unsigned char> local(maximum*s.maxTriangles*3);
    auto count=meshopt_buildMeshlets(descriptors.data(),vertices.data(),local.data(),input.data(),input.size(),
        &mesh.vertices[0].position.x,mesh.vertices.size(),sizeof(Vertex),s.maxVertices,s.maxTriangles,0);
    for(std::size_t i=0;i<count;++i) {
        auto m=descriptors[i]; Cluster c; c.primitive=b.primitive;
        c.vertices.assign(vertices.begin()+m.vertex_offset,vertices.begin()+m.vertex_offset+m.vertex_count);
        c.triangles.assign(local.begin()+m.triangle_offset,local.begin()+m.triangle_offset+3*m.triangle_count);
        std::vector<Index> expanded;
        for(auto t:c.triangles) expanded.push_back(c.vertices.at(t));
        c.bounds=bounds(mesh,expanded); b.clusters.push_back(Index(h.clusters.size())); h.clusters.push_back(std::move(c));
    }
    b.bounds=bounds(mesh,input);
}
// Exact index-edge components: conservative at attribute splits, never weld shading vertices.
// This experimental policy intentionally leaves UV-face domains separate.
std::vector<std::vector<Index>> components(const std::vector<Index>& input) {
    std::vector<Index> parent(input.size()/3); std::iota(parent.begin(),parent.end(),0);
    auto root=[&](Index i) { while(parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; } return i; };
    std::map<Edge,std::vector<Index>> incident;
    for(Index t=0;t<parent.size();++t) for(unsigned k=0;k<3;++k)
        incident[std::minmax(input[3*t+k],input[3*t+(k+1)%3])].push_back(t);
    for(const auto& [edge,faces]:incident) {
        (void)edge; require(faces.size()<=2,"nonmanifold index edge: conventional fallback required");
        if(faces.size()==2) parent[root(faces[1])]=root(faces[0]);
    }
    std::map<Index,std::vector<Index>> output;
    for(Index t=0;t<parent.size();++t) output[root(t)].insert(output[root(t)].end(),input.begin()+3*t,input.begin()+3*t+3);
    std::vector<std::vector<Index>> result;
    for(auto& [id,part]:output) { (void)id; result.push_back(std::move(part)); } return result;
}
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

Result CookMesh(MeshView input,const Settings& settings,CancellationToken cancel) {
    Result result;
    try {
        cancellation(cancel);
        // Conservative admission estimate for STL adjacency/retained hierarchy plus native scratch.
        const std::uint64_t planned=EstimateCookAdmission(input,settings);
        result.measurements.plannedWorkingBytes=planned;
        Budget budget{0,0,std::size_t(settings.maxWorkingBytes-planned/2)}; BudgetScope scope(budget);
        auto output=std::make_shared<Hierarchy>(); auto& h=*output;
        h.settings=settings;
        h.fallback.name=input.name;
        h.fallback.vertices.assign(input.vertices.begin(),input.vertices.end());
        h.fallback.indices.assign(input.indices.begin(),input.indices.end());
        h.fallback.primitives.assign(input.primitives.begin(),input.primitives.end());
        h.fallback.hasMorphTargets=input.hasMorphTargets;h.fallback.hasSkinAttributes=input.hasSkinAttributes; // after checked admission
        {StageTimer timer{result.measurements.sourceValidationMs};ValidateSourceGlobal(h,cancel);}
        const auto& mesh=h.fallback;
        // Explicit packed attribute buffer: never reinterpret Vertex's booleans/padding.
        std::vector<std::array<float,12>> attributes;
        for(auto v:mesh.vertices) attributes.push_back({v.normal.x,v.normal.y,v.normal.z,v.uv.x,v.uv.y,
            v.uv1.x,v.uv1.y,v.tangent.x,v.tangent.y,v.tangent.z,v.tangent.w,float(v.hasTangent)});
        const float weights[12]={.1f,.1f,.1f,.1f,.1f,.1f,.1f,.1f,.1f,.1f,.1f,1};
        for(Index primitive=0;primitive<mesh.primitives.size();++primitive) {
            const auto p=mesh.primitives[primitive];
            std::vector<Index> original(mesh.indices.begin()+p.firstIndex,mesh.indices.begin()+p.firstIndex+p.indexCount);
            for(const auto& component:components(original)) {
                cancellation(cancel); auto begin=Clock::now();
                Bundle initial; initial.primitive=primitive; meshlets(h,initial,component);
                std::vector<Index> active;
                // Each finest-level bundle contains one leaf meshlet; parent bundles may contain several.
                for(auto cluster:initial.clusters) {
                    Bundle leaf; leaf.primitive=primitive; leaf.clusters={cluster}; leaf.bounds=h.clusters[cluster].bounds;
                    active.push_back(Index(h.bundles.size())); h.bundles.push_back(std::move(leaf));
                }
                result.measurements.leavesMs+=elapsed(begin);
                for(Index level=1;level<=settings.maxLevels && active.size()>1;++level) {
                    cancellation(cancel); begin=Clock::now();
                    std::vector<Index> flattened,counts,partition(active.size());
                    for(auto id:active) { auto data=indices(h,h.bundles[id]); counts.push_back(Index(data.size()));
                        flattened.insert(flattened.end(),data.begin(),data.end()); }
                    auto count=
#ifdef VG_QUALIFICATION_MORTON_CONTROL
                        QualificationMortonPartition(partition,flattened,counts,mesh,settings.targetGroupSize);
#else
                        meshopt_partitionClusters(partition.data(),flattened.data(),flattened.size(),counts.data(),
                        active.size(),&mesh.vertices[0].position.x,mesh.vertices.size(),sizeof(Vertex),settings.targetGroupSize);
#endif
                    std::vector<std::vector<Index>> groups(count);
                    for(std::size_t i=0;i<active.size();++i) groups.at(partition[i]).push_back(active[i]);
                    result.measurements.partitionMs+=elapsed(begin);
                    std::vector<Index> next;
                    for(const auto& group:groups) {
                        cancellation(cancel);
                        if(group.size()<2 || group.size()>12) {if(group.size()>12)++result.measurements.stalledGroups;next.insert(next.end(),group.begin(),group.end());continue;}
                        begin=Clock::now(); std::vector<Index> source;
                        for(auto id:group) { auto data=indices(h,h.bundles[id]); source.insert(source.end(),data.begin(),data.end()); }
                        // Bound individual noninterruptible calls as well as total input admission.
                        if(source.size()>65536*3) { next.insert(next.end(),group.begin(),group.end()); ++result.measurements.stalledGroups; continue; }
                        const auto before=boundary(source);
                        std::vector<unsigned char> locks(mesh.vertices.size(),0);
                        for(auto e:before) locks[e.first]=locks[e.second]=1;
                        std::vector<Index> simplified(source.size()); float metric=0;
                        auto size=meshopt_simplifyWithAttributes(simplified.data(),source.data(),source.size(),
                            &mesh.vertices[0].position.x,mesh.vertices.size(),sizeof(Vertex),
                            attributes[0].data(),sizeof(attributes[0]),weights,12,locks.data(),(source.size()/6)*3,
                            settings.absoluteError,meshopt_SimplifyLockBorder|meshopt_SimplifySparse|meshopt_SimplifyErrorAbsolute,&metric);
                        result.measurements.simplifyMs+=elapsed(begin);
                        simplified.resize(size); cancellation(cancel);
                        if(size==0 || size>=source.size() || !std::isfinite(metric) || before!=boundary(simplified)) {
                            next.insert(next.end(),group.begin(),group.end()); ++result.measurements.stalledGroups; continue;
                        }
                        GlobalStatistics globalStatistics;
                        try {
                            {StageTimer timer{result.measurements.localValidationMs};ValidateReplacementSurface(mesh,source,simplified);}
                            {StageTimer timer{result.measurements.crossRegionMs};ValidateCandidateGlobal(h,simplified,group,cancel,&globalStatistics);}
                        }
                        catch(const std::runtime_error& e) {
                            result.measurements.candidateBvhNodes+=globalStatistics.nodes;result.measurements.candidateTrianglePairs+=globalStatistics.pairs;
                            if(result.measurements.rejectedReasons.size()<8)result.measurements.rejectedReasons.push_back(std::string(e.what()).substr(0,512));
                            next.insert(next.end(),group.begin(),group.end()); ++result.measurements.rejectedGroups; continue;
                        }
                        result.measurements.candidateBvhNodes+=globalStatistics.nodes;result.measurements.candidateTrianglePairs+=globalStatistics.pairs;
                        double localError=0;
                        try {StageTimer timer{result.measurements.errorMs};localError=ConservativeReplacementError(mesh,source,simplified);}
                        catch(const std::runtime_error& e){if(result.measurements.rejectedReasons.size()<8)result.measurements.rejectedReasons.push_back(std::string(e.what()).substr(0,512));next.insert(next.end(),group.begin(),group.end());++result.measurements.rejectedGroups;continue;}
                        Bundle parent; parent.primitive=primitive; parent.level=level; parent.children=group;
                        parent.simplifierMetric=metric;
                        std::uint64_t stored=0;for(const auto& c:h.clusters)stored+=c.triangles.size()/3;
                        if(stored+size/3>settings.maxGlobalTriangles){next.insert(next.end(),group.begin(),group.end());++result.measurements.rejectedGroups;continue;}
                        {StageTimer timer{result.measurements.parentMeshletsMs};meshlets(h,parent,simplified);}
                        auto enclosure=parent.bounds; double childError=0;
                        for(auto id:group) { enclosure=merge(enclosure,h.bundles[id].bounds); childError=std::max(childError,h.bundles[id].positionalBound); }
                        const auto infinity=std::numeric_limits<double>::infinity();
                        parent.positionalBound=(childError==0 && localError==0)?0:std::nextafter(childError+localError,infinity);
                        require(std::isfinite(parent.positionalBound),"positional error overflow");
                        parent.bounds=enclosure;
                        next.push_back(Index(h.bundles.size())); h.bundles.push_back(std::move(parent));
                    }
                    if(next.size()>=active.size()) break;
                    active=std::move(next);
                }
                h.roots.insert(h.roots.end(),active.begin(),active.end());
            }
        }
        h.stalledGroups=result.measurements.stalledGroups;h.rejectedGroups=result.measurements.rejectedGroups;
        cancellation(cancel); auto begin=Clock::now(); ValidateHierarchy(h);
        result.measurements.validationMs=elapsed(begin); result.measurements.thirdPartyPeakBytes=budget.peak;
        result.hierarchy=std::move(output);
    } catch(const std::exception& e) { result.error=e.what(); }
    return result;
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
