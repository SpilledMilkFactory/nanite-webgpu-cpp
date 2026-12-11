#include "GeometryStructural.h"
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
using detail::bounds;using detail::merge;using detail::encloses;using detail::boundary;using detail::triangles;using detail::indices;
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

}
