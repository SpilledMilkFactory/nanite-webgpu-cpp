#pragma once
// Independent binary64 CPU oracle for the declared 8-bit subpixel coverage policy.
// Test-only: never supplies hierarchy selection, page demand or production pixels.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <bit>

namespace hybrid_reference {
using V=std::array<double,4>;
using P=std::array<double,2>;
struct Pixel {std::uint32_t id=UINT32_MAX;float depth=1;};
inline double plane(const V& v,unsigned p) {
    switch(p){case 0:return v[0]+v[3];case 1:return v[3]-v[0];case 2:return v[1]+v[3];
        case 3:return v[3]-v[1];case 4:return v[2];default:return v[3]-v[2];}
}
inline P screen(const V& v,unsigned w,unsigned h){return {(v[0]/v[3]*.5+.5)*w,(-v[1]/v[3]*.5+.5)*h};}
inline double edge(P a,P b,P p){return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]);}
inline std::vector<Pixel> raster(const std::vector<V>& triangles,unsigned w,unsigned h,bool snappedDepth=true) {
    std::vector<Pixel> pixels(w*h);
    for(unsigned id=0;id<triangles.size()/3;id++) {
        const auto a=triangles[id*3],b=triangles[id*3+1],c=triangles[id*3+2];
        if(a[3]<1e-6 || b[3]<1e-6 || c[3]<1e-6)continue;
        const auto sa=screen(a,w,h),sb=screen(b,w,h),sc=screen(c,w,h);const auto area=edge(sa,sb,sc);
        if(std::abs(area)<1./65536)continue;
        std::vector<V> polygon{a,b,c};
        for(unsigned p=0;p<6 && !polygon.empty();p++) {
            std::vector<V> next;auto previous=polygon.back();auto dp=plane(previous,p);
            for(auto v:polygon){const auto d=plane(v,p);
                if((dp>=0)!=(d>=0)){V intersection{};const auto t=dp/(dp-d);
                    for(unsigned j=0;j<4;j++)intersection[j]=previous[j]+t*(v[j]-previous[j]);next.push_back(intersection);}
                if(d>=0)next.push_back(v);previous=v;dp=d;
            }polygon=std::move(next);
        }
        if(polygon.size()<3)continue;
        P lo{1e20,1e20},hi{-1e20,-1e20};
        for(auto v:polygon){const auto s=screen(v,w,h);for(unsigned j=0;j<2;j++){lo[j]=std::min(lo[j],s[j]);hi[j]=std::max(hi[j],s[j]);}}
        if(hi[0]-lo[0]>8 || hi[1]-lo[1]>8)continue;
        bool uncertain=false;for(auto v:polygon){const auto s=screen(v,w,h);for(auto component:s){const auto subpixel=component*256;
            uncertain=uncertain || std::abs(subpixel-std::floor(subpixel)-.5)<=.000001;}}
        for(unsigned t=1;t+1<polygon.size();t++){
            auto x=screen(polygon[0],w,h),y=screen(polygon[t],w,h),z=screen(polygon[t+1],w,h);
            for(auto* point:{&x,&y,&z})for(auto& component:*point)component=std::nearbyint(component*256);
            const auto snapped=edge(x,y,z);uncertain=uncertain || snapped==0 || ((snapped<0)!=(area<0));
        }
        if(uncertain)continue;
        for(unsigned t=1;t+1<polygon.size();t++) {
            auto x=screen(polygon[0],w,h),y=screen(polygon[t],w,h),z=screen(polygon[t+1],w,h);
            const auto ux=x,uy=y,uz=z;
            for(auto* point:{&x,&y,&z})for(auto& component:*point)component=std::nearbyint(component*256);
            if(edge(x,y,z)==0)continue;
            const auto sx=x,sy=y,sz=z;const auto signedArea=edge(sx,sy,sz);
            if(signedArea<0)std::swap(y,z);
            auto covered=[](P a,P b,P p){const auto e=edge(a,b,p);const auto dx=b[0]-a[0],dy=b[1]-a[1];return e>0 || (e==0 && (dy<0 || (dy==0 && dx>0)));};
            for(unsigned py=0;py<h;py++)for(unsigned px=0;px<w;px++) {
                P center{px+.5,py+.5},fixed{center[0]*256,center[1]*256};
                if(!covered(x,y,fixed)||!covered(y,z,fixed)||!covered(z,x,fixed))continue;
                const auto dx=snappedDepth?sx:ux,dy=snappedDepth?sy:uy,dz=snappedDepth?sz:uz;
                const auto dp=snappedDepth?fixed:center;
                const auto za=(edge(dy,dz,dp)*polygon[0][2]/polygon[0][3]+edge(dz,dx,dp)*polygon[t][2]/polygon[t][3]+edge(dx,dy,dp)*polygon[t+1][2]/polygon[t+1][3])/edge(dx,dy,dz);
                if(!(za>=0 && za<1))continue;const auto depth=float(za);auto& out=pixels[py*w+px];
                if(depth<out.depth || (depth==out.depth && id+1<out.id))out={id+1,depth};
            }
        }
    }return pixels;
}
}
