#pragma once
#include "GeometryCook.h"

namespace nanite_webgpu::cpu {
// Qualification-only policy: both surfaces must be embedded, consistently oriented
// graphs in one coordinate projection, with exactly the same directed boundary.
// This validates ONE replacement region, not interactions with other regions.
// Throws on invalid, numerically ambiguous, or over-budget input. No repairs.
void ValidateReplacementSurface(const Mesh& mesh,
    std::span<const std::uint32_t> fine, std::span<const std::uint32_t> coarse);
// Requires the local replacement validity check above. Bounds the continuous
// bidirectional distance by correspondence along its dropped coordinate axis.
double ConservativeReplacementError(const Mesh&,
    std::span<const std::uint32_t> fine,std::span<const std::uint32_t> coarse);
}
