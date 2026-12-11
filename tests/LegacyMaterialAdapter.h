#pragma once
#include "nanite_webgpu/HybridShaders.h"
#include <charconv>
#include <stdexcept>
#include <array>
#include <cstring>
// Test-only bridge from the unchanged original material body to the explicit
// generic shader contract. This consumer adapter is NOT linked into the library.
namespace nanite_test {
using nanite_webgpu::HybridShaderSources;
void replace(std::string& s,std::string_view before,std::string_view after) {
    const auto at=s.find(before);if(at==s.npos)throw std::runtime_error("Hybrid shared shader contract changed");
    s.replace(at,before.size(),after);
}
std::string fragmentFunction(std::string_view source) {
    const auto start=source.find("@fragment\n    fn fragment_shader_main(");
    if(start==source.npos)throw std::runtime_error("Hybrid production fragment entry changed");
    const auto body=source.find('{',start);unsigned braces=0,comments=0;bool line=false;
    for(auto i=body;i<source.size();++i){const char c=source[i],next=i+1<source.size()?source[i+1]:0;
        if(line){if(c=='\n')line=false;continue;}
        if(comments){if(c=='/' && next=='*'){++comments;++i;}else if(c=='*' && next=='/'){--comments;++i;}continue;}
        if(c=='/' && next=='/'){line=true;++i;continue;}if(c=='/' && next=='*'){comments=1;++i;continue;}
        if(c=='{')++braces;else if(c=='}' && --braces==0)return std::string(source.substr(start,i+1-start));
    }
    throw std::runtime_error("Hybrid production fragment body changed");
}
std::string BuildHybridDiagnosticShader(std::string_view pbr,unsigned field) {
    if(!field)return std::string(pbr);
    const bool high=(field&64u)!=0;field&=63u;
    std::string expression,marker="        var baseColor = u.color;";
    if(field==40)expression="1.0";
    else if(field<=4)expression=std::string(field<=2?"in.uv.":"in.uv1.")+"xy"[(field-1)%2];
    else if(field<=7)expression=std::string("in.n.")+"xyz"[field-5];
    else if(field<=11)expression=std::string("in.tangent.")+"xyzw"[field-8];
    else if(field<=14)expression=std::string("in.worldPos.")+"xyz"[field-12];
    else if(field<=22)expression=std::string((field-15)%4<2?"dpdxFine(":"dpdyFine(")+
        (field<19?"in.uv).":"in.uv1).")+"xy"[(field-15)%2];
    else if(field<=25){expression=std::string("sampledTangentNormal.")+"xyz"[field-23];marker="        if (u.pbrFlags.x > 0u) {";}
    else if(field<=28){expression=std::string("surfaceNormal.")+"xyz"[field-26];marker="        if (u.materialParams.y > 0.5 || u.pbrFlags.x > 0u) {";}
    else if(field<=31){expression=std::string("baseColor.")+"rgb"[field-29];marker="        if (u.materialParams.y > 0.5 || u.pbrFlags.x > 0u) {";}
    else if(field<=34){expression=std::string("baseColor.")+"rgb"[field-32];marker="        return baseColor;";}
    else if(field<=37){expression=std::array{"metallic","roughness","occlusion"}[field-35];marker="        if (u.materialParams.y > 0.5 || u.pbrFlags.x > 0u) {";}
    else throw std::runtime_error("Unassigned hybrid diagnostic field");
    std::string result(pbr);
    replace(result,marker,"        return hybrid_diagnostic_bits("+expression+");\n"+marker);
    result+=high?R"(
fn hybrid_diagnostic_bits(value:f32)->vec4f {
 return vec4f(vec3f(f32(bitcast<u32>(value)>>24u)/255.0),1.0);
}
)":R"(
fn hybrid_diagnostic_bits(value:f32)->vec4f {
 let bits=bitcast<u32>(value);return vec4f(vec4u(bits,bits>>8u,bits>>16u,bits>>24u)&vec4u(255u))/255.0;
}
)";
    return result;
}

inline std::string AdaptLegacyMaterial(std::string_view pbr) {
    const auto originalFragment=fragmentFunction(pbr);
    HybridShaderSources result;
    result.render=std::string(pbr);
    replace(result.render,"@fragment\n    fn fragment_shader_main(in: VertexOut,\n                            @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f",
        "fn hybrid_shade(in:VertexOut, frontFacing:bool, uvDx:vec2f, uvDy:vec2f, uv1Dx:vec2f, uv1Dy:vec2f)->vec4f");
    replace(result.render,"textureSample(\n            texNormal, normalSampler, select(in.uv, in.uv1, u.uvSets.z == 1u))",
        "textureSampleGrad(texNormal,normalSampler,select(in.uv,in.uv1,u.uvSets.z==1u),select(uvDx,uv1Dx,u.uvSets.z==1u),select(uvDy,uv1Dy,u.uvSets.z==1u))");
    for(auto role:{std::array<const char*,4>{"texColor","texSampler","baseUv","u.uvSets.x"},
                   {"texMetalRough","mrSampler","mrUv","u.uvSets.y"},
                   {"texOcclusion","occlusionSampler","aoUv","u.uvSets.w"},
                   {"texEmissive","emissiveSampler","eUv","u.emissiveUv.x"}}) {
        replace(result.render,std::string("textureSample(")+role[0]+", "+role[1]+", "+role[2]+")",
            std::string("textureSampleGrad(")+role[0]+","+role[1]+","+role[2]+",select(uvDx,uv1Dx,"+role[3]+"==1u),select(uvDy,uv1Dy,"+role[3]+"==1u))");
    }
    replace(result.render,"textureSample(texColor, texSampler, in.uv)","textureSampleGrad(texColor,texSampler,in.uv,uvDx,uvDy)");
    for(const auto& pair:std::array<std::array<const char*,2>,4>{{
        {"dpdxFine(in.uv)","uvDx"},{"dpdyFine(in.uv)","uvDy"},
        {"dpdxFine(in.uv1)","uv1Dx"},{"dpdyFine(in.uv1)","uv1Dy"}}}) {
        if(result.render.find(pair[0])!=result.render.npos)replace(result.render,pair[0],pair[1]);
    }
    // Keep hardware's original implicit texture sampling EXACTLY unchanged.
    // The second generated entry shares its source body, not an independently
    // maintained material implementation, and specializes only compute gradients.
    return result.render+originalFragment;
}
inline HybridShaderSources BuildTestHybridShaders(std::string_view pbr) {
 return nanite_webgpu::BuildHybridShaders(AdaptLegacyMaterial(pbr),
#ifdef NANITE_WEBGPU_WGPU
 nanite_webgpu::VisibilityAtomic::NativeU64
#else
 nanite_webgpu::VisibilityAtomic::DawnVec2
#endif
 );
}
}
