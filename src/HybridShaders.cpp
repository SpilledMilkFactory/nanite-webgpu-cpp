#include "nanite_webgpu/HybridShaders.h"
#include "nanite_webgpu/GpuDrivenShaders.h"
#include "nanite_webgpu/HybridRasterShaders.h"
#include <stdexcept>
namespace nanite_webgpu {
namespace {void replace(std::string& s,std::string_view before,std::string_view after) {
 auto at=s.find(before);if(at==s.npos)throw std::runtime_error("internal geometry shader contract changed");s.replace(at,before.size(),after);
}}
HybridShaderSources BuildHybridShaders(std::string_view material,VisibilityAtomic atomic) {
    std::string pulling(GpuPullingShader);
    replace(pulling,"@vertex fn vg_vertex(@builtin(vertex_index) id:u32)","fn hybrid_vertex_data(id:u32)");
    const auto declarations=pulling.substr(0,pulling.find("fn hybrid_vertex_data"));
    const std::string extra=R"(
@group(3) @binding(3) var<storage,read> visibility:array<vec2u>;
@group(3) @binding(4) var<storage,read> hybridArguments:array<vec4u>;
@group(3) @binding(5) var<uniform> hybrid:HybridParameters;
@group(3) @binding(6) var<storage,read> triangleRecords:array<HybridRecord>;
)";
    HybridShaderSources result;
    result.render=std::string(material);
    result.render+=pulling+std::string(HybridRasterCommon)+extra+R"(
@vertex fn hybrid_hardware(@builtin(vertex_index) id:u32)->VertexOut {
 var v=hybrid_vertex_data(id);
 let owner=triangleRecords[id/3u].header;
 if(owner.x==1u && owner.y>=3u && owner.y<=10u && owner.w==1u){v.clipPos=vec4f(2,2,2,1);}
 return v;
}
@vertex fn hybrid_fullscreen(@builtin(vertex_index) id:u32)->@builtin(position) vec4f {
 let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(p[id],0,1);
}
struct HybridOutput {@location(0) color:vec4f,@builtin(frag_depth) depth:f32,}
@fragment fn hybrid_resolve(@builtin(position) pixel:vec4f)->HybridOutput {
 let p=vec2u(pixel.xy);if(any(p>=hybrid.dimensions.xy)){discard;}
 let record=visibility[p.y*hybrid.dimensions.x+p.x];
 if(record.x==0u || record.x==0xffffffffu || record.y>=0x3f800000u){discard;}
 if(hybrid.bounds.y<3u || record.x-1u>(hybrid.bounds.y-3u)/3u){discard;}
 let id=(record.x-1u)*3u;let args=hybridArguments[hybrid.bounds.x];
 if(id<args.z || id-args.z>=args.x || id>hybrid.bounds.y || hybrid.bounds.y-id<3u){discard;}
 let polygon=hybrid_record_polygon(triangleRecords[id/3u]);if(!polygon.eligible){discard;}
 let a=hybrid_vertex_data(id);let b=hybrid_vertex_data(id+1u);let c=hybrid_vertex_data(id+2u);
 let sample=hybrid_sample(polygon,vec2i(p));if(!sample.covered){discard;}
 let w=sample.weights;let wx=sample.dx;let wy=sample.dy;
 // Difference form preserves constant attributes exactly and avoids cancelling
 // large world-coordinate products. It is still perspective-correct interpolation.
 var v:VertexOut;v.clipPos=pixel;v.worldPos=a.worldPos+(b.worldPos-a.worldPos)*w.y+(c.worldPos-a.worldPos)*w.z;
 v.n=a.n+(b.n-a.n)*w.y+(c.n-a.n)*w.z;v.tangent=a.tangent+(b.tangent-a.tangent)*w.y+(c.tangent-a.tangent)*w.z;
 v.uv=a.uv+(b.uv-a.uv)*w.y+(c.uv-a.uv)*w.z;v.uv1=a.uv1+(b.uv1-a.uv1)*w.y+(c.uv1-a.uv1)*w.z;v.clusterDebug=a.clusterDebug;
 // Reconstruct helper samples from this SAME clipped fan, even outside its
 // coverage. Never read a neighboring visibility ID or cross a material seam.
 // The qualified NVIDIA implicit sampler uses COARSE quad derivatives: both
 // gradients are based on the upper-left helper lane, not the current row or
 // column. Fine derivatives reproduce the retained 23-channel stress failure.
 let origin=floor(pixel.xy*.5)*2.0+vec2f(.5);
 let left=hybrid_interpolate(polygon,sample.fan,origin);
 let right=hybrid_interpolate(polygon,sample.fan,origin+vec2f(1.0,0.0));
 let top=left;
 let bottom=hybrid_interpolate(polygon,sample.fan,origin+vec2f(0.0,1.0));
 if(!left.covered || !right.covered || !top.covered || !bottom.covered){discard;}
 // Derivatives subtract the rounded interpolated attribute at helper lanes,
 // not barycentric differences before attribute reconstruction. These are
 // algebraically equivalent over reals, but not over binary32 or texture LOD.
 let uvLeft=a.uv+(b.uv-a.uv)*left.weights.y+(c.uv-a.uv)*left.weights.z;
 let uvRight=a.uv+(b.uv-a.uv)*right.weights.y+(c.uv-a.uv)*right.weights.z;
 let uvTop=a.uv+(b.uv-a.uv)*top.weights.y+(c.uv-a.uv)*top.weights.z;
 let uvBottom=a.uv+(b.uv-a.uv)*bottom.weights.y+(c.uv-a.uv)*bottom.weights.z;
 let uv1Left=a.uv1+(b.uv1-a.uv1)*left.weights.y+(c.uv1-a.uv1)*left.weights.z;
 let uv1Right=a.uv1+(b.uv1-a.uv1)*right.weights.y+(c.uv1-a.uv1)*right.weights.z;
 let uv1Top=a.uv1+(b.uv1-a.uv1)*top.weights.y+(c.uv1-a.uv1)*top.weights.z;
 let uv1Bottom=a.uv1+(b.uv1-a.uv1)*bottom.weights.y+(c.uv1-a.uv1)*bottom.weights.z;
 let dx=uvRight-uvLeft;let dy=uvBottom-uvTop;let dx1=uv1Right-uv1Left;let dy1=uv1Bottom-uv1Top;
 var out:HybridOutput;out.color=hybrid_shade(v,polygon.front,dx,dy,dx1,dy1);out.depth=bitcast<f32>(record.y);return out;
}
// Reconstructing attributes/depth in binary32 is not bit-equivalent to the
// qualified native interpolator (clipped UV/filter thresholds and downstream
// fluid depth consumers expose that difference). Resolve using it ONLY at samples won by
// actual atomic compute visibility. No captured values or CPU-selected triangles.
// This deliberately trades extra vertex/raster work for strict material parity.
struct HybridClippedVertex {
 @invariant @builtin(position) clipPos:vec4f,
 @location(0) worldPos:vec3f, @location(1) n:vec3f,
 @location(2) uv:vec2f, @location(3) uv1:vec2f,
 @location(4) tangent:vec4f, @location(5) @interpolate(flat) clusterDebug:u32,
 @location(6) @interpolate(flat) triangle:u32,
}
@vertex fn hybrid_native_vertex(@builtin(vertex_index) id:u32)->HybridClippedVertex {
 let v=hybrid_vertex_data(id);var out:HybridClippedVertex;
 out.clipPos=v.clipPos;out.worldPos=v.worldPos;out.n=v.n;out.uv=v.uv;out.uv1=v.uv1;
 out.tangent=v.tangent;out.clusterDebug=v.clusterDebug;out.triangle=id/3u;
 let h=triangleRecords[out.triangle].header;
 if(h.x!=1u || h.y<3u || h.y>10u || h.w!=1u){out.clipPos=vec4f(2,2,2,1);}
 return out;
}
@fragment fn hybrid_native_resolve(in:HybridClippedVertex)->@location(0) vec4f {
 // Evaluate gradients before visibility divergence. Helpers belong to the same
 // native source primitive, including clip edges, never neighboring IDs/materials.
 let dx=dpdxCoarse(in.uv);let dy=dpdyCoarse(in.uv);
 let dx1=dpdxCoarse(in.uv1);let dy1=dpdyCoarse(in.uv1);
 let pixel=vec2u(in.clipPos.xy);if(any(pixel>=hybrid.dimensions.xy)){discard;}
 let key=visibility[pixel.y*hybrid.dimensions.x+pixel.x];
 if(key.x!=in.triangle+1u || key.y>=0x3f800000u){discard;}
 let h=triangleRecords[in.triangle].header;
 if(h.x!=1u || h.y<3u || h.y>10u || h.w!=1u){discard;}
 var v:VertexOut;v.clipPos=in.clipPos;v.worldPos=in.worldPos;v.n=in.n;
 v.uv=in.uv;v.uv1=in.uv1;v.tangent=in.tangent;v.clusterDebug=in.clusterDebug;
 // Use the SAME fixed-function depth conversion as hardware color, not a
 // binary32 approximation written back as frag_depth. The f32 key still owns
 // source-local visibility; native raster depth owns subsequent scene depth.
 return hybrid_shade(v,h.z!=0u,dx,dy,dx1,dy1);
}
)";
    auto computeDecl=declarations;
    while(computeDecl.find("@group(3)")!=computeDecl.npos)replace(computeDecl,"@group(3)","@group(0)");
    result.raster="enable atomic_vec2u_min_max;\n"+computeDecl+std::string(HybridRasterCommon)+R"(
@group(0) @binding(3) var<storage,read_write> atomicVisibility:array<atomic<vec2u>>;
@group(0) @binding(4) var<storage,read> hybridArguments:array<vec4u>;
@group(0) @binding(5) var<uniform> hybrid:HybridParameters;
@group(0) @binding(6) var<storage,read_write> triangleRecords:array<HybridRecord>;
)"+std::string(HybridRasterCompute);
    // Ordinary writes and atomic writes use distinct modules/passes, never alias
    // access declarations in one module. Clear uses no extension operations.
    replace(result.raster,"@compute @workgroup_size(64)\nfn hybrid_clear(@builtin(global_invocation_id) gid:vec3u) {\n if(gid.x<hybrid.dimensions.x*hybrid.dimensions.y){visibility[gid.x]=vec2u(0xffffffffu);}\n}\n","");
    result.clear=std::string(HybridRasterCommon.substr(0,HybridRasterCommon.find("struct HybridPolygon")))+R"(
@group(0) @binding(3) var<storage,read_write> visibility:array<vec2u>;
@group(0) @binding(5) var<uniform> hybrid:HybridParameters;
@compute @workgroup_size(64) fn hybrid_clear(@builtin(global_invocation_id) gid:vec3u) {
 if(gid.x<hybrid.dimensions.x*hybrid.dimensions.y){visibility[gid.x]=vec2u(0xffffffffu);}
})";
    if(atomic==VisibilityAtomic::NativeU64) {
        replace(result.raster,"enable atomic_vec2u_min_max;\n","");
        replace(result.raster,"array<atomic<vec2u>>","array<atomic<u64>>");
        replace(result.raster,"atomicStoreMin(&atomicVisibility[u32(pixel.y)*hybrid.dimensions.x+u32(pixel.x)],vec2u(id/3u+1u,bitcast<u32>(max(z,0.0))))",
            "atomicMin(&atomicVisibility[u32(pixel.y)*hybrid.dimensions.x+u32(pixel.x)],(u64(bitcast<u32>(max(z,0.0)))<<32u)|u64(id/3u+1u))");
    } else if(atomic!=VisibilityAtomic::DawnVec2)throw std::invalid_argument("unknown visibility atomic profile");
    return result;
}

std::string BuildHybridCompactionShader() {
    // Stable 64-triangle workgroup scan, bounded block-prefix, then parallel
    // emission. Separate passes provide global ordering. Source order preserves
    // native equal-depth draw ordering; no atomic append or CPU selection.
    return R"(
struct HybridParameters {vp:mat4x4f,dimensions:vec4u,bounds:vec4u,}
struct HybridRecord {vertices:array<vec4f,10>,barycentrics:array<vec4f,10>,header:vec4u,}
@group(0) @binding(4) var<storage,read> original:array<vec4u>;
@group(0) @binding(5) var<uniform> hybrid:HybridParameters;
@group(0) @binding(6) var<storage,read_write> records:array<HybridRecord>;
@group(0) @binding(7) var<storage,read_write> output:array<u32>;
fn hybrid_hardware_owned(id:u32)->bool {
 let owner=records[id/3u].header;
 return !(owner.x==1u && owner.y>=3u && owner.y<=10u && owner.w==1u);
}
var<workgroup> scan:array<u32,64>;
@compute @workgroup_size(64) fn hybrid_compact_blocks(@builtin(global_invocation_id) gid:vec3u,
 @builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
 let args=original[hybrid.bounds.x];let id=args.z+gid.x*3u;
 var count=0u;if(gid.x<args.x/3u && hybrid_hardware_owned(id)){count=1u;}
 scan[lane]=count;workgroupBarrier();
 for(var offset=1u;offset<64u;offset*=2u) {
  var previous=0u;if(lane>=offset){previous=scan[lane-offset];}
  workgroupBarrier();scan[lane]+=previous;workgroupBarrier();
 }
 let prefixBase=arrayLength(&original)*4u+hybrid.bounds.y;
 let blockBase=prefixBase+hybrid.bounds.y/3u;
 if(gid.x<args.x/3u){output[prefixBase+id/3u]=scan[lane]-count;}
 if(lane==63u && group.x<(args.x/3u+63u)/64u){output[blockBase+args.z/3u+group.x]=scan[63];}
}
@compute @workgroup_size(1) fn hybrid_compact_prefix() {
 let batch=hybrid.bounds.x;let args=original[batch];
 let blocks=(args.x/3u+63u)/64u;
 let base=arrayLength(&original)*4u+hybrid.bounds.y+hybrid.bounds.y/3u+args.z/3u;
 var count=0u;
 for(var block=0u;block<blocks;block++){let n=output[base+block];output[base+block]=count;count+=n;}
 output[batch*4u]=count*3u;output[batch*4u+1u]=1u;
 output[batch*4u+2u]=args.z;output[batch*4u+3u]=0u;
}
@compute @workgroup_size(64) fn hybrid_compact_emit(@builtin(global_invocation_id) gid:vec3u) {
 let args=original[hybrid.bounds.x];if(gid.x>=args.x/3u){return;}
 let id=args.z+gid.x*3u;if(!hybrid_hardware_owned(id)){return;}
 let base=arrayLength(&original)*4u;
 let prefixBase=base+hybrid.bounds.y;let blockBase=prefixBase+hybrid.bounds.y/3u;
 let destination=output[prefixBase+id/3u]+output[blockBase+args.z/3u+gid.x/64u];
 for(var j=0u;j<3u;j++){output[base+args.z+destination*3u+j]=id+j;}
}
)";
}

}
