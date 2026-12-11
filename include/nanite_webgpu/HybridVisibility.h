#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace nanite_webgpu {
// Runtime layout 1. x is the low word, y the high word under the qualified
// atomic-vec2u-min-max operation. Never serialize these frame-local records.
struct alignas(8) HybridVisibility {
    std::uint32_t reference=UINT32_MAX,depth=UINT32_MAX;
    static HybridVisibility Fragment(float z,std::uint32_t triangle) {
        if(!std::isfinite(z) || z<0 || z>=1 || triangle>=UINT32_MAX-1)
            throw std::invalid_argument("Invalid hybrid visibility fragment");
        return {triangle+1,std::bit_cast<std::uint32_t>(z==0?0.f:z)};
    }
    bool Empty()const{return reference==UINT32_MAX && depth==UINT32_MAX;}
    std::uint64_t Ordered()const{return (std::uint64_t(depth)<<32)|reference;}
};
static_assert(sizeof(HybridVisibility)==8 && alignof(HybridVisibility)==8);
struct alignas(16) HybridTriangleRecord {
    float clip[10][4],coordinates[10][4];
    std::uint32_t header[4]; // compute-owned, clipped count, front face, runtime layout1
};
static_assert(sizeof(HybridTriangleRecord)==336 && offsetof(HybridTriangleRecord,header)==320);
}
