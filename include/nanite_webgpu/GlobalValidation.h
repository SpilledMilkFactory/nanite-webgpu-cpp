#pragma once
#include "GeometryCook.h"

namespace nanite_webgpu::cpu {
// Conservative separation certification, not a collision-response system.
// Uncertain contacts fail closed. The same policy is used at admission and load.
struct GlobalStatistics { std::uint64_t nodes=0, pairs=0; };
void ValidateGlobal(const Hierarchy&, CancellationToken={}, GlobalStatistics* =nullptr);
void ValidateSourceGlobal(const Hierarchy&, CancellationToken={});
void ValidateCandidateGlobal(const Hierarchy&, std::span<const std::uint32_t> triangles,
    std::span<const std::uint32_t> children, CancellationToken={}, GlobalStatistics* =nullptr);
}
