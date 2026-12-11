#pragma once
#include "ReferenceSelector.h"
#include <cstddef>

namespace nanite_webgpu {
// Runtime-only ABI. These are not persisted artifact records.
struct alignas(16) GpuBundle {
    float minimum[4]{}, maximum[4]{}; // w: outward positional error / reserved
    std::uint32_t links[4]{}; // subtree end, first cluster-list entry, count, original bundle ID
    std::uint32_t domain[4]{}; // primitive, child count, level, reserved
};
static_assert(sizeof(GpuBundle)==64);
static_assert(offsetof(GpuBundle,links)==32 && offsetof(GpuBundle,domain)==48);
struct CutCapacity {
    std::uint64_t bundles=0, clusters=0, indices=0;
    std::vector<std::uint64_t> primitiveIndices;
};
struct GpuHierarchyPacking {
    std::vector<GpuBundle> bundles; // preorder; refinement advances, acceptance skips subtree
    std::vector<std::uint32_t> clusters;
    CutCapacity capacity;
};
// Caller supplies a semantically validated immutable revision. Independently checks
// forest ownership/ranges and computes max(parent, sum(children)), not leaf counts.
GpuHierarchyPacking PackGpuHierarchy(const cpu::Hierarchy&);
float GpuLower(double);
float GpuUpper(double);

// Common per-view/instance preprocessing, not per-bundle CPU selection.
struct alignas(16) GpuSelectionInstance {
    float model[16]{}; // uploaded vertex space -> world, for the pulling shader
    float clipLower[5][4]{},clipUpper[5][4]{}; // local -> clip x/y/z/w/(w-z)
    float factors[4]{}; // conservative transform norm, camera row norms x/y/w
    float policy[4]{}; // width/2, height/2, downward pixel target, reserved
    std::uint32_t config[4]{}; // mode, disable-frustum, debug mode, request rotation
};
static_assert(sizeof(GpuSelectionInstance)==272);
static_assert(offsetof(GpuSelectionInstance,clipLower)==64 && offsetof(GpuSelectionInstance,clipUpper)==144 &&
              offsetof(GpuSelectionInstance,factors)==224 && offsetof(GpuSelectionInstance,config)==256);
GpuSelectionInstance PackGpuInstance(const math::Mat4& entityWorld,const math::Mat4& sourceToEngine,
                                    const SelectionView&,const SelectionPolicy&,bool disableFrustum=false);
}
