#pragma once
#include <string>
#include <string_view>
namespace nanite_webgpu {
enum class VisibilityAtomic {DawnVec2,NativeU64};
struct HybridShaderSources {std::string clear,raster,render;};
// Material supplies documented VertexOut/frame/helpers, ordinary fragment_shader_main
// and hybrid_shade with explicit gradients. Geometry never parses consumer shader text.
HybridShaderSources BuildHybridShaders(std::string_view material,VisibilityAtomic);
std::string BuildHybridCompactionShader();
}
