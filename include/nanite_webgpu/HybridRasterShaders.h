#pragma once
#include <string_view>
namespace nanite_webgpu {
// Shared classification/clipping code used by BOTH hardware ownership and compute.
// No global append buffers; each invocation is bounded by ten clipped vertices
// and an 8x8 pixel footprint. Invalid/uncertain triangles stay hardware-owned.
inline constexpr std::string_view HybridRasterCommon=R"WGSL(
struct HybridParameters {
 vp:mat4x4f,
 dimensions:vec4u, // width,height,mirrored,doubleSided
 bounds:vec4u, // batch,reference capacity,vertex capacity,instance count
}
struct HybridPolygon { vertices:array<vec4f,10>, barycentrics:array<vec3f,10>, errors:array<vec4f,10>, count:u32, eligible:bool, front:bool, }
// Explicit 336-byte storage layout. No bool is serialized into storage.
struct HybridRecord { vertices:array<vec4f,10>, barycentrics:array<vec4f,10>, header:vec4u, }
fn hybrid_record_polygon(record:HybridRecord)->HybridPolygon {
 var p:HybridPolygon;
 if(record.header.x!=1u || record.header.y<3u || record.header.y>10u || record.header.w!=1u){return p;}
 p.count=record.header.y;p.eligible=true;p.front=record.header.z!=0u;
 for(var i=0u;i<p.count;i++){p.vertices[i]=record.vertices[i];p.barycentrics[i]=record.barycentrics[i].xyz;}
 return p;
}
fn hybrid_finite(v:vec4f)->bool {return all((bitcast<vec4u>(v)&vec4u(0x7fffffffu))<vec4u(0x7f800000u));}
fn hybrid_position(id:u32)->vec4f {
 let r=vgReferences[id];let at=r.x*14u;
 return hybrid.vp*(vgInstances[r.y].model*vec4f(vgVertices[at],vgVertices[at+1u],vgVertices[at+2u],1));
}
fn hybrid_position_error(id:u32)->vec4f {
 let r=vgReferences[id];let at=r.x*14u;let m=vgInstances[r.y].model;
 let p=vec4f(vgVertices[at],vgVertices[at+1u],vgVertices[at+2u],1);let world=m*p;
 let magnitude=abs(m[0])*abs(p.x)+abs(m[1])*abs(p.y)+abs(m[2])*abs(p.z)+abs(m[3]);
 let projected=abs(hybrid.vp[0])*abs(world.x)+abs(hybrid.vp[1])*abs(world.y)+abs(hybrid.vp[2])*abs(world.z)+abs(hybrid.vp[3])*abs(world.w);
 let propagated=abs(hybrid.vp[0])*magnitude.x+abs(hybrid.vp[1])*magnitude.y+abs(hybrid.vp[2])*magnitude.z+abs(hybrid.vp[3])*magnitude.w;
 // 1e-6 exceeds twice gamma(7) for binary32 dot products, including
 // outward evaluation slack. Covers contracted vs invariant vertex arithmetic.
 return (projected+propagated)*.000001;
}
fn hybrid_plane_error(e:vec4f,p:u32)->f32 {
 switch p {case 0u,1u:{return (e.x+e.w)*1.000001;}case 2u,3u:{return (e.y+e.w)*1.000001;}
 case 4u:{return e.z;}default:{return (e.z+e.w)*1.000001;}}
}
fn hybrid_plane(v:vec4f,p:u32)->f32 {
 switch p {case 0u:{return v.x+v.w;}case 1u:{return v.w-v.x;}
 case 2u:{return v.y+v.w;}case 3u:{return v.w-v.y;}
 case 4u:{return v.z;}default:{return v.w-v.z;}}
}
fn hybrid_screen(v:vec4f)->vec2f {
 return (vec2f(v.x,-v.y)/v.w*.5+vec2f(.5))*vec2f(hybrid.dimensions.xy);
}
fn hybrid_edge(a:vec2f,b:vec2f,p:vec2f)->f32 {return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
fn hybrid_triangle(id:u32)->HybridPolygon {
 var out:HybridPolygon;out.count=3u;
 if(id>hybrid.bounds.y || hybrid.bounds.y-id<3u){return out;}
 let owner=vgReferences[id].y;
 for(var j=0u;j<3u;j++) {
  let r=vgReferences[id+j];
  if(r.x>=hybrid.bounds.z || r.y>=hybrid.bounds.w || r.y!=owner){return out;}
  let v=hybrid_position(id+j);
  let offset=r.x*14u;
  if(any(abs(vec4f(vgVertices[offset+6u],vgVertices[offset+7u],vgVertices[offset+8u],vgVertices[offset+9u]))>vec4f(1e8))){return out;}
  // Camera-plane/near-zero W stays hardware; never divide uncertain W.
  if(!hybrid_finite(v) || v.w<0.000001 || v.w>1e15){return out;}
  out.vertices[j]=v;
  out.errors[j]=hybrid_position_error(id+j);
  if(!hybrid_finite(out.errors[j])){return out;}
  out.barycentrics[j]=vec3f(select(0.0,1.0,j==0u),select(0.0,1.0,j==1u),select(0.0,1.0,j==2u));
 }
 let original=hybrid_edge(hybrid_screen(out.vertices[0]),hybrid_screen(out.vertices[1]),hybrid_screen(out.vertices[2]));
 if(abs(original)<0.0000152587890625 || abs(original)>1e20){return out;}
 out.front=(original<0.0)!=(hybrid.dimensions.z!=0u);
 if(!out.front && hybrid.dimensions.w==0u){return out;}
 for(var plane=0u;plane<6u;plane++) {
  if(out.count==0u){return out;}
  var next:array<vec4f,10>;var errors:array<vec4f,10>;var coordinates:array<vec3f,10>;var count=0u;
  var a=out.vertices[out.count-1u];var ea=out.errors[out.count-1u];var ba=out.barycentrics[out.count-1u];var da=hybrid_plane(a,plane);
  if(abs(da)<=hybrid_plane_error(ea,plane)){return out;}
  for(var j=0u;j<out.count;j++) {
   let b=out.vertices[j];let db=hybrid_plane(b,plane);
   let eb=out.errors[j];let erra=hybrid_plane_error(ea,plane);let errb=hybrid_plane_error(eb,plane);
   if(abs(db)<=errb){return out;}
   if((da>=0)!=(db>=0)) {
    if(count>=10u){return out;}
    let denominator=da-db;let de=(erra+errb+abs(denominator)*.000001)*1.000001;
    if(abs(denominator)<=de){return out;}
    let t=clamp(da/denominator,0.0,1.0);let v=mix(a,b,t);
    let te=(erra+abs(t)*de)/(abs(denominator)-de)+.000001*(1.0+abs(t));
    let error=((1.0-t)*ea+t*eb+te*(abs(b-a)+ea+eb)+.000001*(abs(a)+abs(b)))*1.000001;
    if(!hybrid_finite(error)){return out;}
    if(!hybrid_finite(v) || v.w<0.000001){return out;}
    next[count]=v;errors[count]=error;coordinates[count]=mix(ba,out.barycentrics[j],t);count++;
   }
   if(db>=0) {if(count>=10u){return out;}next[count]=b;errors[count]=eb;coordinates[count]=out.barycentrics[j];count++;}
   a=b;ea=eb;ba=out.barycentrics[j];da=db;
  }
  out.vertices=next;out.errors=errors;out.barycentrics=coordinates;out.count=count;
 }
 if(out.count<3u){return out;}
 var lo=vec2f(1e20);var hi=vec2f(-1e20);
 for(var j=0u;j<out.count;j++) {let s=hybrid_screen(out.vertices[j]);lo=min(lo,s);hi=max(hi,s);}
 // Entire clipped footprint, not world/source triangle count. 8px bounds keep
 // 8-bit subpixel local integer edge products well inside signed 32-bit range.
 if(any(hi-lo>vec2f(8.0))){return out;}
 // Snapping must not reverse/erase a fan's orientation. Hardware owns thin
 // setup-uncertain geometry, including implementation-sensitive half-subpixel
 // rounding ties. This changes ownership, never visibility or source coverage.
 for(var j=0u;j<out.count;j++) {
  let subpixel=hybrid_screen(out.vertices[j])*256.0;
  let v=out.vertices[j];let error=out.errors[j];if(v.w<=error.w){return out;}
  let q=abs(v.xy/v.w);
  let screenError=vec2f(hybrid.dimensions.xy)*.5*((error.xy+q*error.w)/(v.w-error.w)+.000001*(vec2f(1)+q));
  if(any(abs(fract(subpixel)-vec2f(.5))<=screenError*256.0)){return out;}
 }
 for(var j=1u;j+1u<out.count;j++) {
  let a=round(hybrid_screen(out.vertices[0])*256.0);
  let b=round(hybrid_screen(out.vertices[j])*256.0);
  let c=round(hybrid_screen(out.vertices[j+1u])*256.0);
  let snapped=hybrid_edge(a,b,c);
  if(snapped==0.0 || (snapped<0.0)!=(original<0.0)){return out;}
  // The reciprocal-W denominator is affine. Positive values at all four
  // expanded quad-helper corners prove every required helper sample is valid.
  let lower=floor(lo*.5)*2.0-vec2f(1.5);let upper=ceil(hi*.5)*2.0+vec2f(2.5);
  if(!hybrid_interpolate(out,j,lower).covered || !hybrid_interpolate(out,j,upper).covered ||
     !hybrid_interpolate(out,j,vec2f(lower.x,upper.y)).covered || !hybrid_interpolate(out,j,vec2f(upper.x,lower.y)).covered){return out;}
 }
 out.eligible=true;return out;
}
fn hybrid_integer_edge(a:vec2i,b:vec2i,p:vec2i)->i32 {let d=b-a;let q=p-a;return d.x*q.y-d.y*q.x;}
fn hybrid_top_left(a:vec2i,b:vec2i)->bool {let d=b-a;return d.y<0 || (d.y==0 && d.x>0);}
fn hybrid_covered(a:vec2i,b:vec2i,p:vec2i)->bool {let e=hybrid_integer_edge(a,b,p);return e>0 || (e==0 && hybrid_top_left(a,b));}
struct HybridSample { weights:vec3f, dx:vec3f, dy:vec3f, depth:f32, covered:bool, fan:u32, }
fn hybrid_interpolate(polygon:HybridPolygon,triangle:u32,p:vec2f)->HybridSample {
 // Hardware triangle setup interpolates over subpixel-snapped coordinates.
 // Preserve clip-generated attributes in original-triangle barycentric space.
 let va=polygon.vertices[0];let vb=polygon.vertices[triangle];let vc=polygon.vertices[triangle+1u];
 let a=round(hybrid_screen(va)*256.0)/256.0;
 let b=round(hybrid_screen(vb)*256.0)/256.0;
 let c=round(hybrid_screen(vc)*256.0)/256.0;
 var out:HybridSample;let area=hybrid_edge(a,b,c);if(abs(area)<1e-20){return out;}
 let lambda=vec3f(hybrid_edge(b,c,p),hybrid_edge(c,a,p),hybrid_edge(a,b,p))/area;
 let lx=vec3f(b.y-c.y,c.y-a.y,a.y-b.y)/area;let ly=vec3f(c.x-b.x,a.x-c.x,b.x-a.x)/area;
 let reciprocal=vec3f(1.0/va.w,1.0/vb.w,1.0/vc.w);
 let n=lambda*reciprocal;let denominator=dot(n,vec3f(1));if(denominator<1e-20){return out;}
 let coordinates=mat3x3f(polygon.barycentrics[0],polygon.barycentrics[triangle],polygon.barycentrics[triangle+1u]);
 out.weights=(coordinates*n)/denominator;
 let nx=lx*reciprocal;let ny=ly*reciprocal;
 out.dx=(coordinates*nx-out.weights*dot(nx,vec3f(1)))/denominator;
 out.dy=(coordinates*ny-out.weights*dot(ny,vec3f(1)))/denominator;
 let z=va.z/va.w;out.depth=z+(vb.z/vb.w-z)*lambda.y+(vc.z/vc.w-z)*lambda.z;
 out.covered=true;out.fan=triangle;return out;
}
fn hybrid_sample(polygon:HybridPolygon,pixel:vec2i)->HybridSample {
 for(var triangle=1u;triangle+1u<polygon.count;triangle++) {
  let a=hybrid_screen(polygon.vertices[0]);let b=hybrid_screen(polygon.vertices[triangle]);let c=hybrid_screen(polygon.vertices[triangle+1u]);
  let origin=vec2i(floor(min(a,min(b,c))));
  let ai=vec2i(round((a-vec2f(origin))*256.0));var bi=vec2i(round((b-vec2f(origin))*256.0));var ci=vec2i(round((c-vec2f(origin))*256.0));
  let area=hybrid_integer_edge(ai,bi,ci);if(area==0){continue;}if(area<0){let swap=bi;bi=ci;ci=swap;}
  let p=(pixel-origin)*256+vec2i(128);
  if(hybrid_covered(ai,bi,p) && hybrid_covered(bi,ci,p) && hybrid_covered(ci,ai,p)) {
   return hybrid_interpolate(polygon,triangle,vec2f(pixel)+vec2f(.5));
  }
 }
 var out:HybridSample;return out;
}
)WGSL";
inline constexpr std::string_view HybridRasterCompute=R"WGSL(
@compute @workgroup_size(64)
fn hybrid_clear(@builtin(global_invocation_id) gid:vec3u) {
 if(gid.x<hybrid.dimensions.x*hybrid.dimensions.y){visibility[gid.x]=vec2u(0xffffffffu);}
}
@compute @workgroup_size(64)
fn hybrid_raster(@builtin(global_invocation_id) gid:vec3u) {
 let args=hybridArguments[hybrid.bounds.x];
 if(args.z>hybrid.bounds.y || args.x>hybrid.bounds.y-args.z || args.z%3u!=0u || args.x%3u!=0u){return;}
 if(gid.x>=args.x/3u){return;}let id=args.z+gid.x*3u;
 let polygon=hybrid_triangle(id);
 // Header always publishes ownership. Hardware-only triangles never consume
 // clip payload; unused slots are not zero-filled every frame. Consumers run
 // after this pass and validate header/count before reading a live payload.
 triangleRecords[id/3u].header=vec4u(select(0u,1u,polygon.eligible),polygon.count,select(0u,1u,polygon.front),1u);
 if(polygon.eligible){for(var i=0u;i<polygon.count;i++){
  triangleRecords[id/3u].vertices[i]=polygon.vertices[i];
  triangleRecords[id/3u].barycentrics[i]=vec4f(polygon.barycentrics[i],0);
 }}
 if(!polygon.eligible){return;}
 for(var triangle=1u;triangle+1u<polygon.count;triangle++) {
  var a=hybrid_screen(polygon.vertices[0]);var b=hybrid_screen(polygon.vertices[triangle]);var c=hybrid_screen(polygon.vertices[triangle+1u]);
  let origin=vec2i(floor(min(a,min(b,c))));
  var ai=vec2i(round((a-vec2f(origin))*256.0));var bi=vec2i(round((b-vec2f(origin))*256.0));var ci=vec2i(round((c-vec2f(origin))*256.0));
  let area=hybrid_integer_edge(ai,bi,ci);if(area==0){continue;}
  if(area<0){let swap=bi;bi=ci;ci=swap;}
  // Include a one-pixel guard around snapped edges. Only local edge tests grant coverage.
  for(var y=-1;y<=9;y++){for(var x=-1;x<=9;x++) {
   let pixel=origin+vec2i(x,y);
   if(any(pixel<vec2i(0)) || any(pixel>=vec2i(hybrid.dimensions.xy))){continue;}
   let sample=vec2i(x*256+128,y*256+128);
   if(!hybrid_covered(ai,bi,sample) || !hybrid_covered(bi,ci,sample) || !hybrid_covered(ci,ai,sample)){continue;}
   let interpolated=hybrid_interpolate(polygon,triangle,vec2f(pixel)+vec2f(.5));if(!interpolated.covered){continue;}
   let z=interpolated.depth;
   if(!(z>=0 && z<1)){continue;}
   atomicStoreMin(&atomicVisibility[u32(pixel.y)*hybrid.dimensions.x+u32(pixel.x)],vec2u(id/3u+1u,bitcast<u32>(max(z,0.0))));
  }}
 }
}
)WGSL";
}
