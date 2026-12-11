#pragma once
#include "Math.h"
#include <stdexcept>

namespace nanite_webgpu {
inline double LinearDeterminant(const math::Mat4& m) {
    return double(m.m[0])*(double(m.m[5])*m.m[10]-double(m.m[9])*m.m[6])-
           double(m.m[4])*(double(m.m[1])*m.m[10]-double(m.m[9])*m.m[2])+
           double(m.m[8])*(double(m.m[1])*m.m[6]-double(m.m[5])*m.m[2]);
}
// Inverse transpose for a baked imported-node normal; normalize in double to
// avoid overflowing/underflowing float length calculations before conversion.
inline math::Vec3 TransformNormal(const math::Mat4& m,const math::Vec3& n) {
    const double det=LinearDeterminant(m);
    if(!std::isfinite(det) || det==0)return m.multiply_vector(n).normalized();
    double x=(double(m.m[5])*m.m[10]-double(m.m[6])*m.m[9])*n.x+
             (double(m.m[9])*m.m[2]-double(m.m[1])*m.m[10])*n.y+
             (double(m.m[1])*m.m[6]-double(m.m[5])*m.m[2])*n.z;
    double y=(double(m.m[8])*m.m[6]-double(m.m[4])*m.m[10])*n.x+
             (double(m.m[0])*m.m[10]-double(m.m[8])*m.m[2])*n.y+
             (double(m.m[4])*m.m[2]-double(m.m[0])*m.m[6])*n.z;
    double z=(double(m.m[4])*m.m[9]-double(m.m[8])*m.m[5])*n.x+
             (double(m.m[8])*m.m[1]-double(m.m[0])*m.m[9])*n.y+
             (double(m.m[0])*m.m[5]-double(m.m[4])*m.m[1])*n.z;
    const double length=std::hypot(x,y,z);
    if(!length)return {0,0,1};
    double factor=(det<0?-1.:1.)/length;return {float(x*factor),float(y*factor),float(z*factor)};
}
}
