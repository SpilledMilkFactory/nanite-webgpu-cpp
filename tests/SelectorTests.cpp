#include "nanite_webgpu/TransformConventions.h"
#include "nanite_webgpu/ReferenceSelector.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace nanite_webgpu;
using namespace nanite_webgpu;
void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
int main() { try {
    // M0 F02 recipe, small deterministic correctness variant, no external art.
    Mesh mesh;
    constexpr unsigned n=16;
    for(unsigned y=0;y<=n;++y) for(unsigned x=0;x<=n;++x) {
        Vertex v;
        float a=2.f*x/n-1,b=2.f*y/n-1;
        v.position={a,b,(a*a+b*b)/4};v.normal={0,0,1};v.uv={float(x)/n,float(y)/n};
        mesh.vertices.push_back(v);
    }
    for(unsigned y=0;y<n;++y) for(unsigned x=0;x<n;++x) {
        unsigned a=y*(n+1)+x;mesh.indices.insert(mesh.indices.end(),{a,a+1,a+n+2,a,a+n+2,a+n+1});
    }
    mesh.primitives.push_back({0,std::uint32_t(mesh.indices.size()),7});
    auto cooked=cpu::CookMesh(mesh);require(bool(cooked),cooked.error.c_str());
    const auto& h=*cooked.hierarchy;
    auto model=math::Mat4::identity();model.m[14]=-5;
    SelectionView view{math::Mat4::identity(),math::Mat4::perspective_rh_zo(1.04719755f,16.f/9,.1f,1000),1920,1080};
    SelectionPolicy policy;
    policy.mode=DetailMode::Finest;auto finest=Select(h,model,view,policy);
    require(bool(finest) && finest.triangles==mesh.indices.size()/3,"finest source coverage");
    cpu::ValidateCut(h,finest.bundles);
    policy.mode=DetailMode::Coarsest;auto coarse=Select(h,model,view,policy);
    require(bool(coarse) && coarse.triangles<finest.triangles,"nontrivial root cut");
    std::uint64_t previous=finest.triangles;
    policy.mode=DetailMode::Automatic;
    for(double target:{.001,.01,.1,1.,4.,16.,64.,4096.}) {
        policy.pixelError=target;auto s=Select(h,model,view,policy);
        require(bool(s),s.fallback.c_str());cpu::ValidateCut(h,s.bundles);
        require(s.maximumProjectedError<=target,"selected error exceeds target");
        require(s.triangles<=previous,"qualified fixture did not coarsen monotonically");previous=s.triangles;
        require(s.bundles==Select(h,model,view,policy).bundles,"nondeterministic cut");
    }
    policy.pixelError=1;
    for(float distance:{.01f,.1f,1.f,5.f,100.f}) {
        model.m[14]=-distance;auto s=Select(h,model,view,policy);require(bool(s),s.fallback.c_str());
        cpu::ValidateCut(h,s.bundles);
        if(distance<.2) require(s.triangles==finest.triangles,"near/inside must refine");
    }
    model.m[14]=-5;
    policy.pixelError=8;
    auto regular=Select(h,model,view,policy);require(bool(regular),"regular projection");
    // Independent double-precision projection of bounded local displacements.
    // Sampling is a regression control for the analytic interval/Jacobian bound,
    // not the proof of continuous-surface geometric approximation supplied by M2.
    auto checkProjection=[&](const SelectionView& camera) {
        auto rootsPolicy=policy;rootsPolicy.mode=DetailMode::Coarsest;
        const auto selected=Select(h,model,camera,rootsPolicy);require(bool(selected),"projection control root cut");
        const auto vp=camera.projection*camera.view;
        auto project=[&](const double p[3]) {
            double world[4]{},clip[4]{};
            for(unsigned r=0;r<4;++r){world[r]=model.m[12+r];for(unsigned c=0;c<3;++c)world[r]+=model.m[c*4+r]*p[c];}
            for(unsigned r=0;r<4;++r)for(unsigned c=0;c<4;++c)clip[r]+=vp.m[c*4+r]*world[c];
            return std::array<double,2>{clip[0]/clip[3]*camera.width*.5,clip[1]/clip[3]*camera.height*.5};
        };
        for(auto id:selected.bundles) {
            const auto& b=h.bundles[id];if(b.children.empty())continue;
            const auto it=std::find(selected.clusters.begin(),selected.clusters.end(),b.clusters.front());
            const double reported=selected.clusterProjectedErrors[std::size_t(it-selected.clusters.begin())];
            for(unsigned k=0;k<128;++k) {
                double p[3],q[3],direction[3]={std::sin(double(k)),std::cos(double(k)),std::sin(.7*k)};
                const double norm=std::hypot(direction[0],direction[1],direction[2]);
                bool inside=true;
                for(unsigned a=0;a<3;++a) {
                    p[a]=(b.bounds.minimum[a]+b.bounds.maximum[a])*.5;
                    q[a]=p[a]+direction[a]/norm*b.positionalBound;
                    inside &= q[a]>=b.bounds.minimum[a] && q[a]<=b.bounds.maximum[a];
                }
                if(inside){const auto a=project(p),c=project(q);
                    require(std::hypot(a[0]-c[0],a[1]-c[1])<=reported+1e-9,"sampled projection exceeded analytic bound");}
            }
        }
    };
    checkProjection(view);
    auto narrow=view;narrow.projection=math::Mat4::perspective_rh_zo(.5f,16.f/9,.1f,1000);
    require(Select(h,model,narrow,policy).triangles>=regular.triangles,"narrow FOV did not preserve required detail");
    auto resized=view;resized.width*=2;resized.height*=2;
    require(Select(h,model,resized,policy).triangles>=regular.triangles,"larger target did not preserve required detail");
    auto shifted=view;shifted.projection.m[8]=.3f;shifted.projection.m[9]=-.2f;
    require(bool(Select(h,model,shifted,policy)),"off-axis projection rejected");
    auto rotated=view;rotated.view.m[0]=0;rotated.view.m[1]=1;rotated.view.m[4]=-1;rotated.view.m[5]=0;
    require(bool(Select(h,model,rotated,policy)),"rotated view rejected");
    view.projection=math::Mat4::orthographic_center_rh_zo(2,2,.1,1000);
    checkProjection(view);
    auto ortho=Select(h,model,view,policy);require(bool(ortho),"ortho failed");
    model.m[14]=-100;require(ortho.bundles==Select(h,model,view,policy).bundles,"ortho distance changed error");
    for(float scale:{1e-10f,1.f,1e10f}) {
        auto affine=math::Mat4::identity();affine.m[0]=-scale;affine.m[5]=2*scale;affine.m[4]=.3f*scale;
        const double bound=ConservativeTransformScale(affine);
        for(unsigned k=0;k<1000;++k) {
            math::Vec3 v{std::sin(float(k)),std::cos(float(k)),std::sin(.7f*k)};v=v.normalized();
            const auto transformed=affine.multiply_vector(v);
            require(std::hypot(double(transformed.x),double(transformed.y),double(transformed.z))<=bound*(1+1e-6),"norm not conservative");
        }
        affine.m[14]=-5;auto s=Select(h,affine,view,policy);require(bool(s),"negative/nonuniform/shear failed");
    }
    auto shear=math::Mat4::identity();shear.m[0]=-2;shear.m[4]=.75f;shear.m[5]=.5f;shear.m[10]=3;
    const math::Vec3 normal{0,1,0},tangent{1,0,0};
    require(std::abs(math::Vec3::dot(TransformNormal(shear,normal),shear.multiply_vector(tangent)))<1e-6,
        "normal is not inverse-transpose perpendicular");
    auto disconnected=mesh;const auto offset=std::uint32_t(mesh.vertices.size());
    for(auto v:mesh.vertices){v.position.x+=4;disconnected.vertices.push_back(v);}
    for(auto index:mesh.indices)disconnected.indices.push_back(index+offset);
    disconnected.primitives[0].indexCount=std::uint32_t(disconnected.indices.size());
    auto forest=cpu::CookMesh(disconnected);require(bool(forest),forest.error.c_str());
    require(forest.hierarchy->roots.size()>1,"expected disconnected roots");
    auto cut=Select(*forest.hierarchy,model,view,policy);require(bool(cut),cut.fallback.c_str());
    cpu::ValidateCut(*forest.hierarchy,cut.bundles);
    auto bad=model;bad.m[0]=0;require(!Select(h,bad,view,policy),"singular accepted");
    bad=model;bad.m[1]=std::numeric_limits<float>::quiet_NaN();require(!Select(h,bad,view,policy),"NaN accepted");
    bad=model;bad.m[0]=std::numeric_limits<float>::max();require(!Select(h,bad,view,policy),"shader-overflowing finite transform accepted");
    auto invalidView=view;invalidView.width=0;require(!Select(h,model,invalidView,policy),"zero surface accepted");
    invalidView=view;invalidView.projection={};require(!Select(h,model,invalidView,policy),"zero projection accepted");
    auto limited=policy;limited.maxBundles=0;auto rejected=Select(h,model,view,limited);
    require(!rejected && rejected.bundles.empty() && rejected.clusters.empty(),"capacity returned partial cut");
    limited=policy;limited.maxVisited=1;require(!Select(h,model,view,limited),"work capacity ignored");
    auto corrupt=h;corrupt.bundles.back().children.push_back(999999);require(!Select(corrupt,model,view,policy),"bad child accepted");
    corrupt=h;corrupt.roots.push_back(corrupt.roots.front());require(!Select(corrupt,model,view,policy),"duplicate root accepted");
    unsigned transitions=0;std::vector<std::uint32_t> lastCut;
    for(unsigned frame=0;frame<120;++frame) {
        model.m[14]=-float(5+.01*std::sin(frame*.25));
        const auto current=Select(h,model,view,policy);require(bool(current),"jitter path selection");
        if(frame && lastCut!=current.bundles)++transitions;lastCut=current.bundles;
    }
    const auto orthoTransitions=transitions;transitions=0;lastCut.clear();model.m[14]=-5;
    view.projection=math::Mat4::perspective_rh_zo(1.04719755f,16.f/9,.1f,1000);
    auto thresholdPolicy=policy;thresholdPolicy.mode=DetailMode::Coarsest;
    const auto thresholdCut=Select(h,model,view,thresholdPolicy);require(bool(thresholdCut),"threshold control");
    policy.pixelError=thresholdCut.maximumProjectedError;
    for(unsigned frame=0;frame<120;++frame) {
        model.m[14]=frame%2 ? -5.001f:-4.999f;
        const auto current=Select(h,model,view,policy);require(bool(current),"threshold path selection");
        if(frame && lastCut!=current.bundles)++transitions;lastCut=current.bundles;
    }
    std::cout<<"selector: source="<<finest.triangles<<" coarse="<<coarse.triangles<<" bundles="<<h.bundles.size()
             <<" orthographic_distance_jitter_transitions="<<orthoTransitions<<"/119"
             <<" perspective_threshold_crossings="<<transitions<<"/119 PASS\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;} }
