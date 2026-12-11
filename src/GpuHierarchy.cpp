#include "nanite_webgpu/GpuHierarchy.h"
#include "nanite_webgpu/CertifiedInterval.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
std::uint64_t add(std::uint64_t a,std::uint64_t b) {
    if(b>UINT32_MAX-a)throw std::runtime_error("GPU hierarchy count addressability");
    return a+b;
}
float rounded(double v,bool upper) {
    // Keep inputs well within the interval shader's finite arithmetic envelope.
    if(!std::isfinite(v) || std::abs(v)>0x1p50)throw std::runtime_error("GPU numeric input range");
    float f=static_cast<float>(v);
    if(upper ? double(f)<v : double(f)>v)
        f=std::nextafter(f,upper?INFINITY:-INFINITY);
    // WGSL permits flushing subnormals. Enclose them with normal endpoints.
    if(std::abs(f)<std::numeric_limits<float>::min() && f!=0)
        f=upper?(f>0?std::numeric_limits<float>::min():0.f):(f<0?-std::numeric_limits<float>::min():0.f);
    return f;
}
}
float GpuLower(double v){return rounded(v,false);}
float GpuUpper(double v){return rounded(v,true);}
GpuHierarchyPacking PackGpuHierarchy(const cpu::Hierarchy& h) {
    if(h.bundles.empty() || h.bundles.size()>262144 || h.clusters.size()>262144 || h.fallback.primitives.empty() ||
       h.fallback.primitives.size()>1024 || h.bundles.size()>1048576/h.fallback.primitives.size())
        throw std::runtime_error("GPU hierarchy admission");
    cpu::ValidateCut(h,h.roots);
    GpuHierarchyPacking out;
    std::vector<CutCapacity> caps(h.bundles.size());
    std::vector<unsigned> owners(h.bundles.size());
    for(std::size_t id=0;id<h.bundles.size();++id) {
        const auto& b=h.bundles[id];auto& c=caps[id];
        if(b.primitive>=h.fallback.primitives.size() || b.clusters.empty() || b.level>=12)
            throw std::runtime_error("GPU bundle domain");
        c.bundles=1;c.primitiveIndices.resize(h.fallback.primitives.size());
        for(auto cluster:b.clusters) {
            if(cluster>=h.clusters.size() || h.clusters[cluster].primitive!=b.primitive)
                throw std::runtime_error("GPU cluster domain");
            c.clusters=add(c.clusters,1);c.indices=add(c.indices,h.clusters[cluster].triangles.size());
        }
        c.primitiveIndices[b.primitive]=c.indices;
        CutCapacity children;children.primitiveIndices.resize(c.primitiveIndices.size());
        for(auto child:b.children) {
            if(child>=id || ++owners[child]!=1)throw std::runtime_error("GPU forest ownership");
            const auto& k=caps[child];
            children.bundles=add(children.bundles,k.bundles);children.clusters=add(children.clusters,k.clusters);
            children.indices=add(children.indices,k.indices);
            for(std::size_t p=0;p<c.primitiveIndices.size();++p)
                children.primitiveIndices[p]=add(children.primitiveIndices[p],k.primitiveIndices[p]);
        }
        c.bundles=std::max(c.bundles,children.bundles);c.clusters=std::max(c.clusters,children.clusters);
        c.indices=std::max(c.indices,children.indices);
        for(std::size_t p=0;p<c.primitiveIndices.size();++p)c.primitiveIndices[p]=std::max(c.primitiveIndices[p],children.primitiveIndices[p]);
    }
    out.capacity.primitiveIndices.resize(h.fallback.primitives.size());
    std::vector<unsigned char> seen(h.bundles.size());
    auto visit=[&](auto&& self,std::uint32_t id,unsigned depth)->void {
        if(id>=h.bundles.size() || seen[id]++ || depth>12)throw std::runtime_error("GPU preorder forest");
        const auto& b=h.bundles[id];const auto location=out.bundles.size();GpuBundle record;
        for(unsigned a=0;a<3;++a){
            if(b.bounds.minimum[a]>b.bounds.maximum[a] || std::max(std::abs(b.bounds.minimum[a]),std::abs(b.bounds.maximum[a]))>0x1p20)
                throw std::runtime_error("GPU local bounds arithmetic envelope");
            record.minimum[a]=GpuLower(b.bounds.minimum[a]);record.maximum[a]=GpuUpper(b.bounds.maximum[a]);}
        if(b.positionalBound<0 || (!b.children.size() && b.positionalBound!=0))throw std::runtime_error("GPU bundle error");
        record.minimum[3]=GpuUpper(b.positionalBound);
        record.links[1]=out.clusters.size();record.links[2]=b.clusters.size();record.links[3]=id;
        record.domain[0]=b.primitive;record.domain[1]=b.children.size();record.domain[2]=b.level;
        out.clusters.insert(out.clusters.end(),b.clusters.begin(),b.clusters.end());out.bundles.push_back(record);
        for(auto child:b.children)self(self,child,depth+1);
        out.bundles[location].links[0]=out.bundles.size();
    };
    for(auto root:h.roots) {
        if(root>=caps.size() || owners[root])throw std::runtime_error("GPU invalid root");
        visit(visit,root,0);const auto& c=caps[root];
        out.capacity.bundles=add(out.capacity.bundles,c.bundles);out.capacity.clusters=add(out.capacity.clusters,c.clusters);
        out.capacity.indices=add(out.capacity.indices,c.indices);
        for(std::size_t p=0;p<c.primitiveIndices.size();++p)
            out.capacity.primitiveIndices[p]=add(out.capacity.primitiveIndices[p],c.primitiveIndices[p]);
    }
    if(out.bundles.size()!=h.bundles.size())throw std::runtime_error("GPU unreachable bundle");
    return out;
}
GpuSelectionInstance PackGpuInstance(const math::Mat4& world,const math::Mat4& source,
    const SelectionView& view,const SelectionPolicy& policy,bool disableFrustum) {
    using cpu::interval::R;
    if(!view.width || !view.height || view.width>16384 || view.height>16384 ||
       !std::isfinite(policy.pixelError) || policy.pixelError<.001 || policy.pixelError>4096)
        throw std::runtime_error("GPU selection view/policy");
    const auto& p=view.projection.m;
    if(p[3]!=0 || p[7]!=0 || p[0]==0 || p[5]==0 || p[10]==0 ||
       !((p[11]==-1 && p[15]==0)||(p[11]==0 && p[15]==1)))throw std::runtime_error("GPU projection convention");
    ConservativeTransformScale(view.view);ConservativeTransformScale(world);
    auto local=world*source;const auto vp=view.projection*view.view;GpuSelectionInstance out;
    for(unsigned i=0;i<16;++i){GpuUpper(vp.m[i]);GpuUpper(world.m[i]);out.model[i]=world.m[i];
        if(std::abs(world.m[i])>0x1p20 || !std::isfinite(source.m[i]) || std::abs(source.m[i])>0x1p20)
            throw std::runtime_error("GPU world/source transform arithmetic envelope");}
    out.factors[0]=GpuUpper(ConservativeTransformScale(local));
    // Bound the ACTUAL staged vertex evaluation as well as M3's composed float
    // matrix. A dot4 needs at most 7 elementary roundings: gamma7 < 2^-20.
    // Distribute that absolute sum-of-products bound over its coefficients.
    // The normal floor covers permitted subnormal flushes (also at cancellation).
    auto expand=[](R v) {
        const auto radius=(R(std::max(std::abs(v.lo),std::abs(v.hi)))*R(0x1p-20)+R(32.*std::numeric_limits<float>::min())).hi;
        return R(cpu::interval::down(v.lo-radius),cpu::interval::up(v.hi+radius));
    };
    const std::array<R,4> zero{R(0),R(0),R(0),R(0)};
    std::array<std::array<R,4>,4> stage{zero,zero,zero,zero},clip{zero,zero,zero,zero};
    R stretchSquared(0);
    for(unsigned r=0;r<4;r++)for(unsigned c=0;c<4;c++) {
        R v(0);for(unsigned k=0;k<4;k++)v=v+R(world.m[k*4+r])*expand(R(source.m[c*4+k]));
        stage[r][c]=expand(v);
        if(r<3 && c<3){const double magnitude=std::max(std::abs(stage[r][c].lo),std::abs(stage[r][c].hi));
            stretchSquared=stretchSquared+R(magnitude)*R(magnitude);}
    }
    out.factors[0]=std::max(out.factors[0],GpuUpper(cpu::interval::up(std::sqrt(stretchSquared.hi))));
    for(unsigned r=0;r<4;r++)for(unsigned c=0;c<4;c++) {
        R v(0);for(unsigned k=0;k<4;k++)v=v+R(vp.m[k*4+r])*stage[k][c];clip[r][c]=expand(v);
    }
    for(unsigned r=0;r<5;++r)for(unsigned c=0;c<4;++c) {
        R v(0);for(unsigned k=0;k<4;++k)
            v=v+(r==4?R(vp.m[k*4+3])-R(vp.m[k*4+2]):R(vp.m[k*4+r]))*R(local.m[c*4+k]);
        const auto actual=r==4?clip[3][c]-clip[2][c]:clip[r][c];
        v=R(std::min(v.lo,actual.lo),std::max(v.hi,actual.hi));
        out.clipLower[r][c]=GpuLower(v.lo);out.clipUpper[r][c]=GpuUpper(v.hi);
        if(std::max(std::abs(v.lo),std::abs(v.hi))>0x1p20)throw std::runtime_error("GPU clip coefficient arithmetic envelope");
    }
    for(unsigned i=0;i<3;++i){const auto r=i==2?3:i;R s(0);
        for(unsigned c=0;c<3;++c)s=s+R(vp.m[c*4+r])*R(vp.m[c*4+r]);
        out.factors[i+1]=GpuUpper(cpu::interval::up(std::sqrt(s.hi)));
    }
    out.policy[0]=float(view.width)*.5f;out.policy[1]=float(view.height)*.5f;out.policy[2]=GpuLower(policy.pixelError);
    if(policy.mode!=DetailMode::Automatic && policy.mode!=DetailMode::Finest && policy.mode!=DetailMode::Coarsest)
        throw std::runtime_error("GPU detail mode");
    out.config[0]=unsigned(policy.mode);out.config[1]=disableFrustum;
    return out;
}
}
