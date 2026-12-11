#pragma once
#include <string_view>
// Consumer material adapter: fixed geometry interface, unrestricted implementation.
inline constexpr std::string_view DemoMaterial=R"WGSL(
struct Frame {viewProj:mat4x4f,}
@group(0) @binding(0) var<uniform> frame:Frame;
struct VertexOut {
 @invariant @builtin(position) clipPos:vec4f,
 @location(0) worldPos:vec3f,@location(1) n:vec3f,
 @location(2) uv:vec2f,@location(3) uv1:vec2f,
 @location(4) tangent:vec4f,@location(5) @interpolate(flat) clusterDebug:u32,
}
fn transformed_normal(m:mat4x4f,n:vec3f)->vec3f{return normalize((m*vec4f(n,0)).xyz);}
fn orientation_sign(m:mat4x4f)->f32{return sign(determinant(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz)));}
fn color(v:VertexOut)->vec4f{return vec4f(.2+v.uv.x*.7,.2+v.uv.y*.7,.25,1);}
@fragment fn fragment_shader_main(v:VertexOut,@builtin(front_facing) front:bool)->@location(0) vec4f{return color(v);}
fn hybrid_shade(v:VertexOut,front:bool,dx:vec2f,dy:vec2f,dx1:vec2f,dy1:vec2f)->vec4f{return color(v);}
)WGSL";
