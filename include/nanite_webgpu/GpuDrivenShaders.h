#pragma once
#include <string_view>
namespace nanite_webgpu {
inline constexpr std::string_view GpuSelectionShader=R"WGSL(
struct Input {
 model: mat4x4f,
 lower: array<vec4f,5>, upper: array<vec4f,5>,
 factors: vec4f, policy: vec4f, config: vec4u,
}
struct Configuration { instances:u32, primitives:u32, batches:u32, stride:u32, }
@group(0) @binding(0) var<storage,read> geometry:array<u32>;
@group(0) @binding(1) var<storage,read> inputs:array<Input>;
@group(0) @binding(2) var<storage,read> indices:array<u32>;
// First instances*primitives records: batch, count, prefix, reserved.
// Remaining records: batch output start, capacity, reserved, reserved.
@group(0) @binding(3) var<storage,read_write> mappings:array<vec4u>;
// Each instance: count, visits, culled, invariant fault, then pairs (preorder ID,error).
@group(0) @binding(4) var<storage,read_write> selected:array<u32>;
@group(0) @binding(5) var<storage,read_write> references:array<vec4u>;
@group(0) @binding(6) var<storage,read_write> arguments:array<vec4u>;
@group(0) @binding(7) var<uniform> cfg:Configuration;
// Optional M6 group. Only the occlusion entry points statically access it;
// the original M4 pipelines and their eight-binding layout remain unchanged.
@group(1) @binding(0) var<storage,read_write> rasterVisibility:array<u32>;
@group(1) @binding(1) var occlusionDepth:texture_2d<f32>;

// No reliance on NaN/Inf propagation or subnormal preservation. Every elementary
// arithmetic result is materialized through its bits, preventing FMA/reassociation
// across interval operations. +/-/* require <=0.5 ULP; / permits 2.5 ULP.
// Eight representable steps cover a power-of-two spacing change as well.
// Underflow is enclosed with +/- min-normal, not flushed inward.
fn upper(v:f32)->f32 {
 let bits=bitcast<u32>(v);let magnitude=bits & 0x7fffffffu;
 if(magnitude<0x00800000u){return bitcast<f32>(0x00800000u);}
 if(magnitude>0x71800000u){return 1e30f;}
 if(v<0){return bitcast<f32>(bits-8u);}return bitcast<f32>(bits+8u);
}
fn lower(v:f32)->f32 {return -upper(-v);}
fn plus(a:vec2f,b:vec2f)->vec2f {return vec2f(lower(a.x+b.x),upper(a.y+b.y));}
fn times(a:vec2f,b:vec2f)->vec2f {
 let p=vec4f(a.x*b.x,a.x*b.y,a.y*b.x,a.y*b.y);
 return vec2f(lower(min(min(p.x,p.y),min(p.z,p.w))),upper(max(max(p.x,p.y),max(p.z,p.w))));
}
fn point(v:f32)->vec2f {return vec2f(v);}
fn posmul(a:f32,b:f32)->f32 {if(a>1e15f || b>1e15f){return 1e30f;}return upper(a*b);}
fn posadd(a:f32,b:f32)->f32 {if(a>1e29f || b>1e29f){return 1e30f;}return upper(a+b);}
fn posdiv(a:f32,b:f32)->f32 {
 if(b<1e-10f || a>1e15f || b>1e20f){return 1e30f;}
 return upper(a/b);
}
fn ranges(node:u32,i:u32,row:u32)->vec2f {
 let base=8u+node*16u;var r=vec2f(inputs[i].lower[row].w,inputs[i].upper[row].w);
 for(var a=0u;a<3u;a++) {
  let c=vec2f(inputs[i].lower[row][a],inputs[i].upper[row][a]);
  r=plus(r,times(c,vec2f(bitcast<f32>(geometry[base+a]),bitcast<f32>(geometry[base+4u+a]))));
 }return r;
}
fn error(node:u32,i:u32)->f32 {
 let base=8u+node*16u;let e=bitcast<f32>(geometry[base+3u]);
 if(geometry[base+13u]==0u){return 0;}
 let w=ranges(node,i,3u);let z=ranges(node,i,2u);let far=ranges(node,i,4u);
 if(w.x<=1e-20f || z.x<=0 || far.x<=0 || w.y>1e20f){return 1e30f;}
 if(e==0){return 0;}
 var axes:vec2f;
 for(var a=0u;a<2u;a++) {
  let clip=ranges(node,i,a);let c=max(abs(clip.x),abs(clip.y));
  axes[a]=posdiv(posmul(inputs[i].policy[a],posadd(inputs[i].factors[a+1u],
    posmul(posdiv(c,w.x),inputs[i].factors.w))),w.x);
 }
 // Avoid WGSL sqrt's inherited inverseSqrt/division accuracy: a checked upper
 // root is computed by bisection in positive float bit space (at most 31 iterations).
 let squared=posadd(posmul(axes.x,axes.x),posmul(axes.y,axes.y));
 if(squared>=1e20f){return 1e30f;}
 var lo=0u;var hi=bitcast<u32>(1e15f);
 for(var j=0u;j<31u;j++) {
  if(hi-lo<=1u){break;}let mid=lo+(hi-lo)/2u;let f=bitcast<f32>(mid);
  if(lower(f*f)>=squared){hi=mid;}else{lo=mid;}
 }
 return posmul(posmul(e,inputs[i].factors.x),bitcast<f32>(hi));
}
fn outside(node:u32,i:u32)->bool {
 if(inputs[i].config.y!=0u){return false;}
 let x=ranges(node,i,0u);let y=ranges(node,i,1u);let z=ranges(node,i,2u);
 let w=ranges(node,i,3u);let far=ranges(node,i,4u);
 return plus(x,w).y<0 || plus(-x.yx,w).y<0 || plus(y,w).y<0 ||
        plus(-y.yx,w).y<0 || z.y<0 || far.y<0;
}
// Runtime-only page extension 1 follows the unchanged legacy hierarchy ranges.
// No extra storage binding and no optional feature is required. Old snapshots
// have no extension and retain the all-resident behavior exactly.
fn page_extension()->u32 {return geometry[6]+geometry[1]*4u;}
fn paged()->bool {return arrayLength(&geometry)>page_extension();}
fn page_ready(cluster:u32)->bool {
 if(!paged()){return true;}
 let e=page_extension();if(geometry[e]!=0x37504756u || geometry[e+1u]!=1u || cluster>=geometry[e+2u]){return false;}
 let m=e+8u+cluster*8u;let r=geometry[6]+cluster*4u;
 return geometry[m]==cluster && geometry[m+1u]!=0xffffffffu && geometry[m+2u]!=0u && geometry[m+2u]==geometry[m+3u] &&
  geometry[m+6u]==geometry[r] && geometry[m+7u]==geometry[r+1u] &&
  geometry[m+5u]<=geometry[e+3u] && geometry[m+4u]<=geometry[e+3u]-geometry[m+5u] &&
  geometry[m+7u]<=geometry[e+4u] && geometry[m+6u]<=geometry[e+4u]-geometry[m+7u];
}
fn request_page(i:u32,page:u32) {
 let base=i*cfg.stride+4u+geometry[3]*2u;
 let capacity=cfg.stride-(4u+geometry[3]*2u)-4u;
 // Owner advances config.w independently of camera/CPU hierarchy selection.
 // A rotating logical-ID window gives every stable feasible page an opportunity
 // even if earlier missing IDs are repeatedly encountered under oversubscription.
 let rotation=inputs[i].config.w%geometry[1];
 if((page+geometry[1]-rotation)%geometry[1]>=capacity){selected[base+1u]=1u;return;}
 for(var j=0u;j<selected[base];j++){if(selected[base+4u+j]==page){return;}}
 if(selected[base]>=capacity){selected[base+1u]=1u;return;}
 selected[base+4u+selected[base]]=page;selected[base]++;
}
fn children_ready(n:u32,i:u32)->bool {
 if(!paged()){return true;}
 let end=geometry[8u+n*16u+8u];var child=n+1u;var ready=true;
 loop {if(child>=end){break;}let b=8u+child*16u;
  for(var j=0u;j<geometry[b+10u];j++){
   let page=geometry[geometry[5]+geometry[b+9u]+j];
   if(!page_ready(page)){ready=false;request_page(i,page);}
  }
  child=geometry[b+8u];
 }return ready;
}
// Debug-only classification of the exact selected bundle. No requests or
// authoritative visibility changes: green fine/satisfied, blue coarse chosen
// by quality, red desired refinement blocked by the immutable residency table.
fn residency_debug(n:u32,i:u32)->u32 {
 if(!paged()){return 0x40000000u;}
 let b=8u+n*16u;if(geometry[b+13u]==0u){return 0x40000001u;}
 let desired=inputs[i].config.x==1u || (inputs[i].config.x==0u && error(n,i)>inputs[i].policy.z);
 if(desired){let end=geometry[b+8u];var child=n+1u;
  loop {if(child>=end){break;}let c=8u+child*16u;
   for(var j=0u;j<geometry[c+10u];j++){if(!page_ready(geometry[geometry[5]+geometry[c+9u]+j])){return 0x40000003u;}}
   child=geometry[c+8u];
  }
 }return 0x40000002u;
}
@compute @workgroup_size(64)
fn select_cut(@builtin(global_invocation_id) gid:vec3u) {
 let i=gid.x;if(i>=cfg.instances){return;}let start=i*cfg.stride;
 selected[start]=0u;selected[start+1u]=0u;selected[start+2u]=0u;selected[start+3u]=0u;
 if(paged()){let requests=start+4u+geometry[3]*2u;for(var j=0u;j<4u;j++){selected[requests+j]=0u;}}
 for(var p=0u;p<cfg.primitives;p++){mappings[i*cfg.primitives+p].y=0u;}
 // The preorder table contains all roots. Entirely outside subtrees still
 // produce their valid LOD cut, but their raster references may be omitted.
 var n=0u;var count=0u;
 loop {
  if(n>=geometry[0]){break;}let b=8u+n*16u;selected[start+1u]++;
  let culled=outside(n,i);var e=0.0f;if(!culled){e=error(n,i);}let children=geometry[b+13u];
  if(!culled && children!=0u && (e>=1e29f || inputs[i].config.x==1u || (inputs[i].config.x==0u && e>inputs[i].policy.z))) {
   if(children_ready(n,i)){n++;continue;}
   selected[start+4u+geometry[3]*2u+2u]++; // residency-limited complete bundles
  }
  if(count>=geometry[3]){selected[start+3u]=1u;return;}
  selected[start+4u+count*2u]=n;selected[start+5u+count*2u]=bitcast<u32>(e);count++;
  if(culled){selected[start+2u]++;}else {
   let primitive=geometry[b+12u];let clusterStart=geometry[b+9u];let clusterCount=geometry[b+10u];
   var indicesCount=0u;
   for(var k=0u;k<clusterCount;k++) {
    let cluster=geometry[geometry[5]+clusterStart+k];indicesCount+=geometry[geometry[6]+cluster*4u+1u];
   }
   mappings[i*cfg.primitives+primitive].y+=indicesCount;
  }
  n=geometry[b+8u];
 }
 selected[start]=count;
}
@compute @workgroup_size(64)
fn prefix_batches(@builtin(global_invocation_id) gid:vec3u) {
 let batch=gid.x;if(batch>=cfg.batches){return;}
 let metadata=mappings[cfg.instances*cfg.primitives+batch];var count=0u;
 for(var i=0u;i<cfg.instances;i++){for(var p=0u;p<cfg.primitives;p++) {
  let at=i*cfg.primitives+p;
  if(mappings[at].x==batch){mappings[at].z=metadata.x+count;count+=mappings[at].y;}
 }}
 if(count>metadata.y){arguments[batch]=vec4u(0u);mappings[cfg.instances*cfg.primitives+batch].z=2u;return;}
 arguments[batch]=vec4u(count,1u,metadata.x,0u);
}
fn emit(i:u32,occluder:bool) {
 if(i>=cfg.instances){return;}let start=i*cfg.stride;
 for(var k=0u;k<selected[start];k++) {
  let n=selected[start+4u+k*2u];let b=8u+n*16u;if(outside(n,i)){continue;}
  let primitive=geometry[b+12u];let at=i*cfg.primitives+primitive;var cursor=mappings[at].z;
  let clustersBegin=geometry[b+9u];let count=geometry[b+10u];
  var metadata=n;
  if(occluder) {
   let z=ranges(n,i,2u);let w=ranges(n,i,3u);let far=ranges(n,i,4u);var bound=1.0f;
   if(w.x>=1e-10f && w.y<=1e20f && z.x>=0 && far.x>0){bound=min(1.0f,upper(1.0f-lower(far.x/w.y)));}
   // One certified bound per bundle, not the same interval computation per
   // emitted vertex. Main color emission restores the preorder ID in word 3.
   metadata=bitcast<u32>(bound);
  }
  for(var c=0u;c<count;c++) {
   let cluster=geometry[geometry[5]+clustersBegin+c];let r=geometry[6]+cluster*4u;
   let first=geometry[r];let length=geometry[r+1u];
   var debug=0u;
   if(inputs[i].config.z==1u){debug=0x10000000u| (cluster+1u);}
   if(inputs[i].config.z==2u){debug=0x20000000u| (geometry[b+14u]+1u);}
   if(inputs[i].config.z==4u){debug=residency_debug(n,i);}
   for(var v=0u;v<length;v++) {
    if(cursor>=arrayLength(&references)){selected[start+3u]=3u;return;}
    references[cursor]=vec4u(indices[first+v],i,debug,metadata);cursor++;
   }
  }
  mappings[at].z=cursor;
 }
}
@compute @workgroup_size(64)
fn emit_references(@builtin(global_invocation_id) gid:vec3u) {emit(gid.x,false);}
// M8.2 shared hardware/hybrid experiment. Each group owns one instance/primitive
// output interval established by prefix_batches. Every lane independently walks
// the same immutable selected cut; only the index stores are striped. No cursor
// in storage is mutated and no cross-workgroup synchronization is assumed.
@compute @workgroup_size(64)
fn emit_references_parallel(@builtin(workgroup_id) group:vec3u,
                            @builtin(local_invocation_index) lane:u32) {
 let i=group.x;let primitive=group.y;
 if(i>=cfg.instances || primitive>=cfg.primitives){return;}
 let start=i*cfg.stride;let at=i*cfg.primitives+primitive;
 var cursor=mappings[at].z;
 for(var k=0u;k<selected[start];k++) {
  let n=selected[start+4u+k*2u];let b=8u+n*16u;
  if(geometry[b+12u]!=primitive || outside(n,i)){continue;}
  for(var c=0u;c<geometry[b+10u];c++) {
   let cluster=geometry[geometry[5]+geometry[b+9u]+c];let r=geometry[6]+cluster*4u;
   let first=geometry[r];let length=geometry[r+1u];
   if(cursor>arrayLength(&references) || length>arrayLength(&references)-cursor){
    if(lane==0u){selected[start+3u]=3u;}return;
   }
   var debug=0u;
   if(inputs[i].config.z==1u){debug=0x10000000u|(cluster+1u);}
   if(inputs[i].config.z==2u){debug=0x20000000u|(geometry[b+14u]+1u);}
   if(inputs[i].config.z==4u){debug=residency_debug(n,i);}
   for(var v=lane;v<length;v+=64u){references[cursor+v]=vec4u(indices[first+v],i,debug,n);}
   cursor+=length;
  }
 }
}
// An occluder-ranking heuristic is not a visibility certificate. Choose one
// current frustum-visible instance per shared source, with stable tie-breaking.
// Existing selected representations, not source AABBs, generate its depth.
@compute @workgroup_size(1)
fn prepare_occluders() {
 var chosen=cfg.instances;var scale=0.0f;
 for(var i=0u;i<cfg.instances;i++) {
  var visible=false;for(var p=0u;p<cfg.primitives;p++){visible=visible || mappings[i*cfg.primitives+p].y!=0u;}
  if(visible && (chosen==cfg.instances || inputs[i].factors.x>scale)){chosen=i;scale=inputs[i].factors.x;}
 }
 for(var i=0u;i<cfg.instances;i++){for(var p=0u;p<cfg.primitives;p++){
  mappings[i*cfg.primitives+p].w=select(0u,1u,i==chosen);
  if(i!=chosen){mappings[i*cfg.primitives+p].y=0u;}
 }}
}
@compute @workgroup_size(64)
fn emit_occluders(@builtin(global_invocation_id) gid:vec3u) {
 if(gid.x>=cfg.instances){return;}
 if(mappings[gid.x*cfg.primitives].w!=0u){emit(gid.x,true);}
}
@compute @workgroup_size(64)
fn emit_visible(@builtin(global_invocation_id) gid:vec3u) {
 let i=gid.x;if(i>=cfg.instances){return;}let start=i*cfg.stride;
 for(var k=0u;k<selected[start];k++) {
  let n=selected[start+4u+k*2u];let b=8u+n*16u;
  // Classification already established frustum/occlusion state. Repeating the
  // interval projection here adds cost but supplies no additional certificate.
  if(rasterVisibility[start+5u+k*2u]==5u || rasterVisibility[start+4u+k*2u]!=0u){continue;}
  let at=i*cfg.primitives+geometry[b+12u];var cursor=mappings[at].z;
  for(var c=0u;c<geometry[b+10u];c++) {
   let cluster=geometry[geometry[5]+geometry[b+9u]+c];let r=geometry[6]+cluster*4u;
   var debug=0u;
   if(inputs[i].config.z==1u){debug=0x10000000u|(cluster+1u);}
   if(inputs[i].config.z==2u){debug=0x20000000u|(geometry[b+14u]+1u);}
   if(inputs[i].config.z==4u){debug=residency_debug(n,i);}
   for(var v=0u;v<geometry[r+1u];v++) {
    if(cursor>=arrayLength(&references)){selected[start+3u]=3u;return;}
    references[cursor]=vec4u(indices[geometry[r]+v],i,debug,n);cursor++;
   }
  }
  mappings[at].z=cursor;
 }
}

// Interval division with positive denominator. Existing eight-step elementary
// enclosures include WGSL division's allowed 2.5 ULP error and spacing changes.
fn divided(a:vec2f,w:vec2f)->vec2f {
 return times(a,vec2f(lower(1.0f/w.y),upper(1.0f/w.x)));
}
// 0 visible/depth order, 1 proven hidden, 2 near/arithmetic uncertainty,
// 3 clipped screen bounds, 4 incomplete depth coverage, 5 frustum-only.
fn hidden(node:u32,i:u32)->u32 {
 let w=ranges(node,i,3u);let z=ranges(node,i,2u);let far=ranges(node,i,4u);
 if(w.x<1e-10f || w.y>1e20f || z.x<=0 || far.x<=0){return 2u;}
 let x=divided(ranges(node,i,0u),w);let y=divided(ranges(node,i,1u),w);
 // z/w = 1-(w-z)/w. The separately captured far-plane coefficients
 // preserve correlation that independent z and w ranges otherwise lose.
 let nearest=lower(1.0f-upper(far.y/w.x));
 if(nearest<=0 || nearest>=1){return 2u;}
 if(x.x < -1 || x.y>1 || y.x < -1 || y.y>1){return 3u;}
 let sx=times(plus(x,vec2f(1)),point(inputs[i].policy.x));
 let sy=times(plus(-y.yx,vec2f(1)),point(inputs[i].policy.y));
 // Two extra physical pixels guard raster edge/sample coverage. All projected
 // interval arithmetic is already outward. Padding remains uncovered.
 let dimensions=textureDimensions(occlusionDepth,0);
 let low=vec2u(max(vec2f(0),floor(vec2f(sx.x,sy.x))-vec2f(2)));
 let high=vec2u(min(vec2f(dimensions-vec2u(1)),ceil(vec2f(sx.y,sy.y))+vec2f(2)));
 var level=0u;var a=low;var b=high;
 loop {
  if(all(b-a<=vec2u(3)) || level+1u>=textureNumLevels(occlusionDepth)){break;}
  level++;a=low>>vec2u(level);b=high>>vec2u(level);
 }
 var depth=0.0f;
 for(var yy=a.y;yy<=b.y;yy++){for(var xx=a.x;xx<=b.x;xx++){
  let sample=textureLoad(occlusionDepth,vec2i(i32(xx),i32(yy)),i32(level)).x;
  if(!(sample>=0 && sample<1)){return 4u;}depth=max(depth,sample);
 }}
 return select(0u,1u,nearest>depth);
}
@compute @workgroup_size(64)
fn classify_occlusion(@builtin(global_invocation_id) gid:vec3u) {
 let i=gid.x;if(i>=cfg.instances){return;}let start=i*cfg.stride;
 // Four diagnostic words: tested bundles, rejected bundles, rejected instances,
 // actual prepass indices. Complete selected[] records are never modified.
 for(var v=0u;v<4u;v++){rasterVisibility[start+v]=0u;}
 for(var p=0u;p<cfg.primitives;p++){rasterVisibility[start+3u]+=mappings[i*cfg.primitives+p].y;}
 // Qualified occluders may always render again in the independent color
 // target. When the original cut had no frustum rejects, its prepass counts
 // are already exactly the required color counts. Keeping these surfaces
 // avoids expensive self-occlusion queries; it never hides extra geometry.
 if(mappings[i*cfg.primitives].w!=0u && selected[start+2u]==0u) {
  for(var k=0u;k<selected[start];k++){rasterVisibility[start+4u+k*2u]=0u;rasterVisibility[start+5u+k*2u]=0u;}
  return;
 }
 var allHidden=true;var root=0u;var rootsTested=0u;
 loop {if(root>=geometry[0]){break;}
  if(!outside(root,i)){rootsTested++;if(hidden(root,i)!=1u){allHidden=false;}}
  root=geometry[8u+root*16u+8u];}
 allHidden=allHidden && rootsTested!=0u;
 if(allHidden){rasterVisibility[start+2u]=1u;}
 for(var p=0u;p<cfg.primitives;p++){mappings[i*cfg.primitives+p].y=0u;}
 if(allHidden && selected[start+2u]==0u) {
  // Root bounds enclose every selected descendant. A whole-instance certificate
  // makes repeated per-leaf interval queries unnecessary. No LOD record changes.
  rasterVisibility[start]=selected[start];rasterVisibility[start+1u]=selected[start];
  for(var k=0u;k<selected[start];k++){rasterVisibility[start+4u+k*2u]=1u;rasterVisibility[start+5u+k*2u]=1u;}
  return;
 }
 for(var k=0u;k<selected[start];k++) {
  let n=selected[start+4u+k*2u];let b=8u+n*16u;
  var reject=false;var reason=5u;
  if(!outside(n,i)){rasterVisibility[start]++;reason=1u;if(!allHidden){reason=hidden(n,i);}reject=reason==1u;
   if(reject){rasterVisibility[start+1u]++;}else{
    var count=0u;for(var c=0u;c<geometry[b+10u];c++) {
     let cluster=geometry[geometry[5]+geometry[b+9u]+c];count+=geometry[geometry[6]+cluster*4u+1u];}
    mappings[i*cfg.primitives+geometry[b+12u]].y+=count;
   }
  }
  rasterVisibility[start+4u+k*2u]=select(0u,1u,reject);
  rasterVisibility[start+5u+k*2u]=reason;
 }
}
)WGSL";

// Appended to the existing PBR shader. Group 3 is independent of the skin group.
// firstInstance remains zero; instance identity comes from compact references.
inline constexpr std::string_view GpuPullingShader=R"WGSL(
@group(3) @binding(0) var<storage,read> vgVertices:array<f32>;
@group(3) @binding(1) var<storage,read> vgReferences:array<vec4u>;
struct VgInstance { model:mat4x4f, lower:array<vec4f,5>, upper:array<vec4f,5>, factors:vec4f, policy:vec4f, config:vec4u, }
@group(3) @binding(2) var<storage,read> vgInstances:array<VgInstance>;
@vertex fn vg_vertex(@builtin(vertex_index) id:u32)->VertexOut {
 let reference=vgReferences[id];let v=reference.x*14u;let model=vgInstances[reference.y].model;
 let pos=vec3f(vgVertices[v],vgVertices[v+1u],vgVertices[v+2u]);
 let normal=vec3f(vgVertices[v+3u],vgVertices[v+4u],vgVertices[v+5u]);
 let tangent=vec4f(vgVertices[v+10u],vgVertices[v+11u],vgVertices[v+12u],vgVertices[v+13u]);
 var out:VertexOut;let world=model*vec4f(pos,1);
 out.clipPos=frame.viewProj*world;out.worldPos=world.xyz;out.n=transformed_normal(model,normal);
 out.uv=vec2f(vgVertices[v+6u],vgVertices[v+7u]);out.uv1=vec2f(vgVertices[v+8u],vgVertices[v+9u]);
 out.tangent=vec4f((model*vec4f(tangent.xyz,0)).xyz,tangent.w*orientation_sign(model));out.clusterDebug=reference.z;
 return out;
}
)WGSL";
}
