#pragma once
#include "Math.h"
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace nanite_webgpu {
// Typed AoS input. All fields are initialized; no implicit basis/unit conversion.
struct Vertex {
 math::Vec3 position{},normal{}; math::Vec2 uv{},uv1{}; math::Vec4 tangent{};
 bool hasTexCoord1=false,hasTangent=false; std::uint32_t joints[8]{}; float weights[8]{};
};
struct Primitive {std::uint32_t firstIndex=0,indexCount=0; std::int32_t materialIndex=-1;};
struct Mesh {
 std::string name; std::vector<Vertex> vertices; std::vector<std::uint32_t> indices;
 std::vector<Primitive> primitives; bool hasMorphTargets=false,hasSkinAttributes=false;
};
// Borrows typed contiguous streams only until synchronous CookMesh returns.
// Producer converts other strides/formats explicitly; arbitrary byte strides are not interpreted.
struct MeshView {
 std::string_view name; std::span<const Vertex> vertices; std::span<const std::uint32_t> indices;
 std::span<const Primitive> primitives; bool hasMorphTargets=false,hasSkinAttributes=false;
 explicit MeshView(const Mesh& m):name(m.name),vertices(m.vertices),indices(m.indices),primitives(m.primitives),hasMorphTargets(m.hasMorphTargets),hasSkinAttributes(m.hasSkinAttributes){}
 MeshView(std::span<const Vertex> v,std::span<const std::uint32_t> i,std::span<const Primitive> p,std::string_view n={}):name(n),vertices(v),indices(i),primitives(p){}
};
static_assert(sizeof(Vertex)==124); // Legacy serialized attribute accounting, not an ABI promise.
}
