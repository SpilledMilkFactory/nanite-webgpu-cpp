#pragma once

#include "GeometryCook.h"
#include "Math.h"

namespace nanite_webgpu {

enum class DetailMode { Automatic, Finest, Coarsest };
struct SelectionView {
    math::Mat4 view = math::Mat4::identity();
    math::Mat4 projection = math::Mat4::identity();
    std::uint32_t width = 0, height = 0;
};
struct SelectionPolicy {
    DetailMode mode = DetailMode::Automatic;
    double pixelError = 1.0;
    std::uint32_t maxVisited = 262144, maxBundles = 65536, maxClusters = 262144;
};
struct Selection {
    std::vector<std::uint32_t> bundles, clusters;
    std::vector<double> clusterProjectedErrors; // Same order as clusters; frozen with a frozen cut.
    std::uint64_t triangles = 0;
    std::uint32_t visited = 0;
    double maximumProjectedError = 0, transformScale = 0;
    std::string fallback;
    explicit operator bool() const noexcept { return fallback.empty() && !bundles.empty(); }
};

// Input must be a previously semantically validated immutable M2 revision.
// Structural closure is independently checked; no cooking or WebGPU operation occurs here.
Selection Select(const cpu::Hierarchy&, const math::Mat4& localToWorld,
                 const SelectionView&, const SelectionPolicy& = {});
// Frobenius norm bounds the spectral norm including shear and reflections.
// Throws for nonfinite/projective/singular transforms, never uses Mat4::inverse's fallback.
double ConservativeTransformScale(const math::Mat4&);

} // namespace nanite_webgpu
