#include "nanite_webgpu/ReferenceSelector.h"
#include "nanite_webgpu/CertifiedInterval.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nanite_webgpu {
namespace {
using Matrix = std::array<double, 16>;
using cpu::interval::R;
bool Finite(const math::Mat4& a) {
    return std::all_of(std::begin(a.m), std::end(a.m), [](float v) { return std::isfinite(v); });
}
Matrix Multiply(const math::Mat4& a, const math::Mat4& b) {
    Matrix out{};
    const auto rendered=a*b; // Identical float32 matrix uploaded by GraphicsManager.
    if(!Finite(rendered))throw std::runtime_error("nonfinite composed camera");
    std::copy(std::begin(rendered.m),std::end(rendered.m),out.begin());
    return out;
}
double ProjectError(const cpu::Bundle& b, const math::Mat4& model,
                    const Matrix& vp, const SelectionView& view, double scale) {
    // The shader first forms worldPos in float32. A finite binary64 projected
    // ratio must not authorize coordinates whose shader intermediates overflow.
    constexpr double shaderLimit=double(std::numeric_limits<float>::max())/16;
    double worldMagnitude[4]{};
    for(unsigned row=0;row<4;++row) {
        R magnitude(std::abs(double(model.m[12+row])));
        for(unsigned c=0;c<3;++c)magnitude=magnitude+R(std::abs(double(model.m[c*4+row])))*
            R(std::max(std::abs(b.bounds.minimum[c]),std::abs(b.bounds.maximum[c])));
        if(!std::isfinite(magnitude.hi) || magnitude.hi>shaderLimit)throw std::runtime_error("instance bounds exceed shader coordinate range");
        worldMagnitude[row]=magnitude.hi;
    }
    for(unsigned row=0;row<4;++row) {
        R magnitude(0);for(unsigned c=0;c<4;++c)magnitude=magnitude+R(std::abs(vp[c*4+row]))*R(worldMagnitude[c]);
        if(!std::isfinite(magnitude.hi) || magnitude.hi>shaderLimit)
            throw std::runtime_error("projection intermediates exceed shader coordinate range");
    }
    double lo[5]{}, hi[5]{};
    for (int row=0;row<5;++row) {
        // clip row composed with local-to-world, computed in binary64.
        R coefficients[4]{R(0),R(0),R(0),R(0)};
        for (int c=0;c<4;++c) for (int k=0;k<4;++k)
            coefficients[c] = coefficients[c]+(row==4 ? R(vp[k*4+3])-R(vp[k*4+2]) : R(vp[k*4+row]))*R(model.m[c*4+k]);
        R range=coefficients[3];
        for (int c=0;c<3;++c) {
            if (!std::isfinite(b.bounds.minimum[c]) || !std::isfinite(b.bounds.maximum[c]) ||
                b.bounds.minimum[c]>b.bounds.maximum[c]) throw std::runtime_error("invalid bundle bounds");
            range=range+coefficients[c]*R(b.bounds.minimum[c],b.bounds.maximum[c]);
        }
        lo[row]=range.lo;hi[row]=range.hi;
        if(!std::isfinite(lo[row]) || !std::isfinite(hi[row]) ||
           std::max(std::abs(lo[row]),std::abs(hi[row]))>shaderLimit)
            throw std::runtime_error("projected bounds exceed shader coordinate range");
    }
    // RH zero-to-one depth: near crossing / behind camera forces complete refinement.
    if (!(lo[3]>0) || !(lo[2]>0) || !(lo[4]>0)) return std::numeric_limits<double>::infinity();
    if (b.positionalBound==0) return 0;
    auto rowNorm=[&](int row) {
        R sum(0);for(int c=0;c<3;++c)sum=sum+R(vp[c*4+row])*R(vp[c*4+row]);
        return cpu::interval::up(std::sqrt(std::max(0.,sum.hi)));
    };
    const double w=lo[3];
    double axes[2]{};
    for (int row=0;row<2;++row) {
        R ratio=R(std::max(std::abs(lo[row]),std::abs(hi[row])))/R(w);
        axes[row]=(R(0.5)*R(row==0?view.width:view.height)*
            (R(rowNorm(row))+ratio*R(rowNorm(3)))/R(w)).hi;
    }
    // Euclidean pixel displacement, not just one screen axis. Jacobian bound holds
    // on the entire descendant-enclosing convex AABB and all correspondence segments.
    const R squared=R(axes[0])*R(axes[0])+R(axes[1])*R(axes[1]);
    return (R(b.positionalBound)*R(scale)*R(cpu::interval::up(std::sqrt(squared.hi)))).hi;
}
}

double ConservativeTransformScale(const math::Mat4& m) {
    if (!Finite(m) || m.m[3]!=0 || m.m[7]!=0 || m.m[11]!=0 || m.m[15]!=1)
        throw std::runtime_error("invalid affine instance transform");
    const double a=m.m[0],b=m.m[4],c=m.m[8],d=m.m[1],e=m.m[5],f=m.m[9],
                 g=m.m[2],h=m.m[6],i=m.m[10];
    const R determinant=R(a)*(R(e)*R(i)-R(f)*R(h))-R(b)*(R(d)*R(i)-R(f)*R(g))+R(c)*(R(d)*R(h)-R(e)*R(g));
    if (!std::isfinite(determinant.lo) || !std::isfinite(determinant.hi) || (determinant.lo<=0 && determinant.hi>=0))
        throw std::runtime_error("singular instance transform");
    R sum(0);
    for (int column=0;column<3;++column) for (int row=0;row<3;++row)
        sum=sum+R(m.m[column*4+row])*R(m.m[column*4+row]);
    return cpu::interval::up(std::sqrt(sum.hi));
}

Selection Select(const cpu::Hierarchy& h,const math::Mat4& model,
                 const SelectionView& view,const SelectionPolicy& policy) {
    Selection result;
    try {
        if (!view.width || !view.height) throw std::runtime_error("zero viewport; skip surface");
        if (!Finite(view.view) || !Finite(view.projection)) throw std::runtime_error("nonfinite camera");
        ConservativeTransformScale(view.view); // affine nonsingular camera, not arbitrary projective view
        const auto& p=view.projection.m;
        if (p[3]!=0 || p[7]!=0 || p[0]==0 || p[5]==0 || p[10]==0 ||
            !((p[11]==-1 && p[15]==0) || (p[11]==0 && p[15]==1)))
            throw std::runtime_error("unsupported projection convention");
        if (!(policy.pixelError>=0.001 && policy.pixelError<=4096) || !std::isfinite(policy.pixelError))
            throw std::runtime_error("invalid pixel error target");
        if(policy.mode!=DetailMode::Automatic && policy.mode!=DetailMode::Finest && policy.mode!=DetailMode::Coarsest)
            throw std::runtime_error("invalid detail policy");
        if (h.settings.maxLevels>12 || h.bundles.empty() || h.roots.empty() || h.roots.size()>policy.maxBundles || h.roots.size()>policy.maxClusters || h.bundles.size()>policy.maxVisited ||
            h.clusters.size()>policy.maxClusters) throw std::runtime_error("hierarchy admission limit");
        // Linear structural validation bounds traversal and rejects duplicate ownership/cycles.
        cpu::ValidateCut(h,h.roots);
        std::vector<unsigned char> ownership(h.bundles.size(),0);
        for (std::size_t id=0;id<h.bundles.size();++id) {
            const auto& b=h.bundles[id];
            if (!std::isfinite(b.positionalBound) || b.positionalBound<0 || b.clusters.empty())
                throw std::runtime_error("invalid bundle error or empty representation");
            if(b.children.empty() && b.positionalBound!=0)throw std::runtime_error("invalid leaf approximation error");
            for (auto child:b.children) {
                if (child>=id || ++ownership[child]!=1 || h.bundles[child].positionalBound>b.positionalBound)
                    throw std::runtime_error("invalid hierarchy ownership or error");
            }
            for (auto cluster:b.clusters) if (cluster>=h.clusters.size())
                throw std::runtime_error("invalid cluster reference");
        }
        result.transformScale=ConservativeTransformScale(model);
        const auto vp=Multiply(view.projection,view.view);
        std::vector<std::uint32_t> stack(h.roots.rbegin(),h.roots.rend());
        while (!stack.empty()) {
            if (++result.visited>policy.maxVisited) throw std::runtime_error("selection traversal capacity");
            auto id=stack.back();stack.pop_back();
            const auto& b=h.bundles[id];
            const double projected=ProjectError(b,model,vp,view,result.transformScale);
            bool refine=!b.children.empty() && (policy.mode==DetailMode::Finest ||
                (policy.mode==DetailMode::Automatic && projected>policy.pixelError));
            if (refine) {
                stack.insert(stack.end(),b.children.rbegin(),b.children.rend());
                continue;
            }
            if (result.bundles.size()>=policy.maxBundles ||
                b.clusters.size()>policy.maxClusters-result.clusters.size())
                throw std::runtime_error("selection output capacity; conventional fallback");
            result.bundles.push_back(id);
            for (auto cluster:b.clusters) {
                result.clusters.push_back(cluster);
                result.clusterProjectedErrors.push_back(b.children.empty()?0:projected);
                result.triangles+=h.clusters[cluster].triangles.size()/3;
            }
            // At finest there is no approximation, including near-plane crossings.
            if (!b.children.empty()) result.maximumProjectedError=std::max(result.maximumProjectedError,projected);
        }
        cpu::ValidateCut(h,result.bundles);
        if (!std::isfinite(result.maximumProjectedError))
            throw std::runtime_error("coarse cut projection cannot be bounded");
    } catch (const std::exception& error) {
        result.bundles.clear();result.clusters.clear();result.clusterProjectedErrors.clear();result.triangles=0;
        result.fallback=error.what();
    }
    return result;
}
}
