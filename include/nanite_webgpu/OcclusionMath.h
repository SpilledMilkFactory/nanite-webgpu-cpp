#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace nanite_webgpu {
// Runtime-only, current-view storage. Padding is explicitly uncovered (1).
// Power-of-two padding makes every mip texel's footprint exactly 2^level pixels,
// including odd/NPOT viewports. No clamped-edge replication of an opaque pixel.
struct OcclusionLayout {
    std::uint32_t width=0,height=0,paddedWidth=0,paddedHeight=0,levels=0;
    std::uint64_t pyramidBytes=0,attachmentBytes=0;
};
inline OcclusionLayout PlanOcclusion(std::uint32_t width,std::uint32_t height,
    std::uint32_t maxDimension,std::uint64_t budget) {
    maxDimension=std::min(maxDimension,16384u);
    if(!width || !height || width>maxDimension || height>maxDimension)
        throw std::runtime_error("Occlusion viewport unavailable");
    auto pad=[&](std::uint32_t n){std::uint32_t p=1;while(p<n){
        if(p>maxDimension/2)throw std::runtime_error("Occlusion padded dimension limit");p*=2;}return p;};
    OcclusionLayout p{width,height,pad(width),pad(height)};
    auto w=p.paddedWidth,h=p.paddedHeight;
    for(;;){p.pyramidBytes+=std::uint64_t(w)*h*4;++p.levels;if(w==1 && h==1)break;
        w=std::max(1u,w/2);h=std::max(1u,h/2);}
    // Logical depth-attachment accounting uses four bytes/texel, not physical VRAM.
    p.attachmentBytes=std::uint64_t(p.paddedWidth)*p.paddedHeight*4;
    if(p.pyramidBytes>budget || p.attachmentBytes>budget-p.pyramidBytes)
        throw std::runtime_error("Occlusion texture budget exceeded");
    return p;
}
inline float QualifiedOcclusionDepth(float d) {
    return std::isfinite(d) && d>=0 && d<=1?d:1.f;
}
inline std::vector<std::vector<float>> ReferenceDepthPyramid(const OcclusionLayout& p,
    std::span<const float> depth) {
    const auto canonical=PlanOcclusion(p.width,p.height,16384,64ull<<20);
    if(p.paddedWidth!=canonical.paddedWidth || p.paddedHeight!=canonical.paddedHeight || p.levels!=canonical.levels)
        throw std::runtime_error("Occlusion reference layout invalid");
    if(depth.size()!=std::uint64_t(p.width)*p.height)throw std::runtime_error("Occlusion reference input size");
    std::vector<std::vector<float>> result(1,std::vector<float>(std::uint64_t(p.paddedWidth)*p.paddedHeight,1));
    for(unsigned y=0;y<p.height;++y)for(unsigned x=0;x<p.width;++x)
        result[0][std::uint64_t(y)*p.paddedWidth+x]=QualifiedOcclusionDepth(depth[std::uint64_t(y)*p.width+x]);
    auto w=p.paddedWidth,h=p.paddedHeight;
    while(w>1 || h>1) {
        const auto nw=std::max(1u,w/2),nh=std::max(1u,h/2);
        std::vector<float> next(std::uint64_t(nw)*nh);
        for(unsigned y=0;y<nh;++y)for(unsigned x=0;x<nw;++x){float far=0;
            for(unsigned dy=0;dy<(h>1?2u:1u);++dy)for(unsigned dx=0;dx<(w>1?2u:1u);++dx)
                far=std::max(far,result.back()[std::uint64_t(y*2+dy)*w+x*2+dx]);
            next[std::uint64_t(y)*nw+x]=far;}
        result.push_back(std::move(next));w=nw;h=nh;
    }
    return result;
}
}
