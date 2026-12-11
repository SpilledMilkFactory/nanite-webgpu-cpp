#pragma once
#include "nanite_webgpu/GeometryPages.h"
namespace n=nanite_webgpu;
n::Mesh grid(unsigned count=16) {
 n::Mesh mesh;for(unsigned y=0;y<=count;++y)for(unsigned x=0;x<=count;++x){n::Vertex v;
 v.position={float(x)/count*2-1,float(y)/count*2-1,0};v.normal={0,0,1};v.uv={float(x)/count,float(y)/count};v.uv1=v.uv;v.tangent={1,0,0,1};mesh.vertices.push_back(v);}
 for(unsigned y=0;y<count;++y)for(unsigned x=0;x<count;++x){auto a=y*(count+1)+x;mesh.indices.insert(mesh.indices.end(),{a,a+1,a+count+2,a,a+count+2,a+count+1});}
 mesh.primitives.push_back({0,std::uint32_t(mesh.indices.size()),-1});return mesh;
}
