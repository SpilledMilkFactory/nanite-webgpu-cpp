#pragma once

#include "Mesh.h"
#include "Cancellation.h"
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nanite_webgpu::cpu {

inline constexpr char MeshoptimizerRevision[]="6daea4695c48338363b08022d2fb15deaef6ac09";
#ifdef VG_QUALIFICATION_MORTON_CONTROL
inline constexpr char AlgorithmProfile[]="gltf-owned-static-v1;qualification-morton-v1;graph-interval-error-v2;sat-bvh-v2";
#else
inline constexpr char AlgorithmProfile[]="gltf-owned-static-v1;native-partition-v1;graph-interval-error-v2;sat-bvh-v2";
#endif
// CPU-only representation. Publication is opt-in; no renderer consumes this yet.
struct Settings {
    friend bool operator==(const Settings&,const Settings&)=default;
    std::uint32_t maxVertices=64, maxTriangles=124, targetGroupSize=4, maxLevels=12;
    float absoluteError=0.02f;
    std::uint64_t maxInputBytes=128ull<<20, maxWorkingBytes=512ull<<20;
    std::uint32_t maxVerticesTotal=1000000, maxIndicesTotal=3000000;
    std::uint32_t maxGlobalTriangles=262144;
    std::uint64_t globalWorkBudget=20000000;
    std::uint64_t candidateWorkBudget=2000000;
};
struct Bounds { std::array<double,3> minimum{},maximum{}; };
struct Cluster {
    std::uint32_t primitive=0;
    std::vector<std::uint32_t> vertices;
    std::vector<std::uint8_t> triangles;
    Bounds bounds;
};
// An entire bundle is the selection unit, NOT an individual meshlet in a parent bundle.
struct Bundle {
    std::uint32_t primitive=0, level=0;
    std::vector<std::uint32_t> clusters, children;
    Bounds bounds;
    double positionalBound=0; // Conservative local-space distance, separate from QEM.
    float simplifierMetric=0;
};
struct Hierarchy {
    Mesh fallback;
    std::vector<Cluster> clusters;
    std::vector<Bundle> bundles;
    std::vector<std::uint32_t> roots;
    Settings settings;
    std::uint32_t stalledGroups=0,rejectedGroups=0;
};
struct Measurements {
    double leavesMs=0, partitionMs=0, simplifyMs=0, validationMs=0;
    double sourceValidationMs=0,localValidationMs=0,crossRegionMs=0,errorMs=0,parentMeshletsMs=0;
    std::uint64_t candidateBvhNodes=0,candidateTrianglePairs=0;
    std::vector<std::string> rejectedReasons; // bounded diagnostic sample, not authoritative geometry
    std::uint64_t thirdPartyPeakBytes=0, plannedWorkingBytes=0;
    std::uint32_t stalledGroups=0, rejectedGroups=0;
};
struct Result {
    std::shared_ptr<const Hierarchy> hierarchy;
    Measurements measurements;
    std::string error;
    explicit operator bool() const noexcept { return bool(hierarchy); }
};

// Private owned input only. No World, graphics, file I/O, or asset database access.
Result CookMesh(MeshView input,const Settings& settings={},CancellationToken cancel={});
std::uint64_t EstimateCookAdmission(MeshView,const Settings&);
inline Result CookMesh(const Mesh& input,const Settings& settings={},CancellationToken cancel={}) {return CookMesh(MeshView(input),settings,cancel);}
inline std::uint64_t EstimateCookAdmission(const Mesh& input,const Settings& settings) {return EstimateCookAdmission(MeshView(input),settings);}
// Structural, local graph-patch, conservative error and global coexistence
// validation. Throws on an unsupported or uncertifiable representation.
// Throws on detected malformed data, never repairs it.
void ValidateHierarchy(const Hierarchy& hierarchy);
// Verifies closure of an explicit cut, not screen-space selection.
void ValidateCut(const Hierarchy& hierarchy,std::span<const std::uint32_t> cut);
} // namespace nanite_webgpu::cpu
