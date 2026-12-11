#pragma once
#include <algorithm>
#include <cmath>
namespace nanite_webgpu::math {
struct Vec2 {
    float x = 0.0f;///< First component; interpretation is supplied by the calling API.
    float y = 0.0f;///< Second component; interpretation is supplied by the calling API.

    /** \brief Construct the zero vector. */
    constexpr Vec2() = default;
    /**
     * \brief Construct a vector from explicit components.
     * \param x_ Initial \ref x component.
     * \param y_ Initial \ref y component.
     */
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}

    /** \brief Compute squared Euclidean length without a square root.
     * \return \f$x^2+y^2\f$. */
    float length_squared() const { return x * x + y * y; }
    /** \brief Compute Euclidean length.
     * \return Computed magnitude \f$\sqrt{x^2+y^2}\f$. */
    float length() const { return std::sqrt(length_squared()); }
    /**
     * \brief Return a unit-length copy when this vector is nonzero.
     * \return Normalized copy, or a zero \ref Vec2 when the length is zero.
     */
    Vec2 normalized() const {
        const float len = length();
        return (len > 0.0f) ? Vec2{x / len, y / len} : Vec2{};
    }
    /** \brief Normalize this vector in place, selecting zero when the computed length is not positive. */
    void normalize() { *this = normalized(); }

    /**
     * \brief Compute the Euclidean dot product of \p a and \p b.
     * \param a Left vector.
     * \param b Right vector.
     * \return Sum of pairwise component products.
     */
    static float dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
};

/** \brief Add \p a and \p b component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise sum. */
inline Vec2 operator+(const Vec2& a, const Vec2& b) { return Vec2{a.x + b.x, a.y + b.y}; }
/** \brief Subtract \p b from \p a component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise difference. */
inline Vec2 operator-(const Vec2& a, const Vec2& b) { return Vec2{a.x - b.x, a.y - b.y}; }
/** \brief Scale \p a by scalar \p s.
 * \param a Vector to scale.
 * \param s Scalar multiplier.
 * \return Scaled vector. */
inline Vec2 operator*(const Vec2& a, float s) { return Vec2{a.x * s, a.y * s}; }
/** \brief Divide \p a by scalar \p s.
 * \param a Vector to divide.
 * \param s Scalar divisor.
 * \return Quotient, or a zero vector when \p s is exactly zero. */
inline Vec2 operator/(const Vec2& a, float s) { return (s != 0.0f) ? Vec2{a.x / s, a.y / s} : Vec2{}; }

/**
 * \brief Three-component single-precision vector with dot and right-handed cross products.
 *
 * Components carry no inherent units or coordinate space.
 * \ingroup core_math
 */
struct Vec3 {
    float x = 0.0f;///< First component; interpretation is supplied by the calling API.
    float y = 0.0f;///< Second component; interpretation is supplied by the calling API.
    float z = 0.0f;///< Third component; interpretation is supplied by the calling API.

    /** \brief Construct the zero vector. */
    constexpr Vec3() = default;
    /**
     * \brief Construct a vector from explicit components.
     * \param x_ Initial \ref x component.
     * \param y_ Initial \ref y component.
     * \param z_ Initial \ref z component.
     */
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    /** \brief Compute squared Euclidean length without a square root.
     * \return \f$x^2+y^2+z^2\f$. */
    float length_squared() const { return x * x + y * y + z * z; }
    /** \brief Compute Euclidean length.
     * \return Computed magnitude \f$\sqrt{x^2+y^2+z^2}\f$. */
    float length() const { return std::sqrt(length_squared()); }
    /**
     * \brief Return a unit-length copy when this vector is nonzero.
     * \return Normalized copy, or a zero \ref Vec3 when the length is zero.
     */
    Vec3 normalized() const {
        const float len = length();
        return (len > 0.0f) ? Vec3{x / len, y / len, z / len} : Vec3{};
    }
    /** \brief Normalize this vector in place, selecting zero when the computed length is not positive. */
    void normalize() { *this = normalized(); }

    /**
     * \brief Compute the Euclidean dot product of \p a and \p b.
     * \param a Left vector.
     * \param b Right vector.
     * \return Sum of pairwise component products.
     */
    static float dot(const Vec3& a, const Vec3& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    /**
     * \brief Compute the right-handed cross product \p a × \p b.
     * \param a Left vector.
     * \param b Right vector.
     * \return Vector perpendicular to \p a and \p b following the right-hand rule.
     */
    static Vec3 cross(const Vec3& a, const Vec3& b) {
        return Vec3{
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        };
    }
};

/** \brief Add \p a and \p b component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise sum. */
inline Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3{a.x + b.x, a.y + b.y, a.z + b.z}; }
/** \brief Subtract \p b from \p a component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise difference. */
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
/** \brief Scale \p a by scalar \p s.
 * \param a Vector to scale.
 * \param s Scalar multiplier.
 * \return Scaled vector. */
inline Vec3 operator*(const Vec3& a, float s) { return Vec3{a.x * s, a.y * s, a.z * s}; }
/** \brief Divide \p a by scalar \p s.
 * \param a Vector to divide.
 * \param s Scalar divisor.
 * \return Quotient, or a zero vector when \p s is exactly zero. */
inline Vec3 operator/(const Vec3& a, float s) { return (s != 0.0f) ? Vec3{a.x / s, a.y / s, a.z / s} : Vec3{}; }

/**
 * \brief Generic four-component single-precision vector, including homogeneous values.
 *
 * The type does not assign coordinate space or enforce a point/direction interpretation.
 * \ingroup core_math
 */
struct Vec4 {
    float x = 0.0f;///< First component.
    float y = 0.0f;///< Second component.
    float z = 0.0f;///< Third component.
    float w = 0.0f;///< Fourth or homogeneous component.

    /** \brief Construct the zero vector. */
    constexpr Vec4() = default;
    /**
     * \brief Construct a vector from four explicit components.
     * \param x_ Initial \ref x component.
     * \param y_ Initial \ref y component.
     * \param z_ Initial \ref z component.
     * \param w_ Initial \ref w component.
     */
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    /**
     * \brief Extend a \ref Vec3 with an explicit homogeneous component.
     * \param v Source for the \ref x, \ref y, and \ref z components.
     * \param w_ Initial \ref w component.
     */
    constexpr Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

/** \brief Add \p a and \p b component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise sum. */
inline Vec4 operator+(const Vec4& a, const Vec4& b) { return Vec4{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
/** \brief Subtract \p b from \p a component-wise.
 * \param a Left vector.
 * \param b Right vector.
 * \return Component-wise difference. */
inline Vec4 operator-(const Vec4& a, const Vec4& b) { return Vec4{a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
/** \brief Scale \p a by scalar \p s.
 * \param a Vector to scale.
 * \param s Scalar multiplier.
 * \return Scaled vector. */
inline Vec4 operator*(const Vec4& a, float s) { return Vec4{a.x * s, a.y * s, a.z * s, a.w * s}; }

struct Mat4 {
 float m[16]{}; // Column-major, multiplies column vectors; RH zero-to-one depth helpers.
static Mat4 identity() {
        Mat4 r{};
        r.m[0] = 1.0f;
        r.m[5] = 1.0f;
        r.m[10] = 1.0f;
        r.m[15] = 1.0f;
        return r;
    }
static Mat4 perspective_rh_zo(float fovYRadians, float aspect, float nearPlane, float farPlane) {
        Mat4 r{};
        const float f = 1.0f / std::tan(fovYRadians * 0.5f);
        r.m[0] = f / aspect;
        r.m[5] = f;
        r.m[10] = farPlane / (nearPlane - farPlane);
        r.m[11] = -1.0f;
        r.m[14] = (farPlane * nearPlane) / (nearPlane - farPlane);
        return r;
    }
static Mat4 orthographic_center_rh_zo(float halfX, float halfY, float nearPlane, float farPlane) {
        Mat4 r = identity();
        r.m[0] = 1.0f / halfX;
        r.m[5] = 1.0f / halfY;
        const float invDepth = 1.0f / (nearPlane - farPlane);
        r.m[10] = invDepth;
        r.m[14] = nearPlane * invDepth;
        return r;
    }
Mat4 operator*(const Mat4& b) const {
        Mat4 out{};
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                out.m[c * 4 + r] =
                    m[0 * 4 + r] * b.m[c * 4 + 0] +
                    m[1 * 4 + r] * b.m[c * 4 + 1] +
                    m[2 * 4 + r] * b.m[c * 4 + 2] +
                    m[3 * 4 + r] * b.m[c * 4 + 3];
            }
        }
        return out;
    }
Vec3 multiply_vector(const Vec3& v) const {
        return Vec3{
            m[0] * v.x + m[4] * v.y + m[8] * v.z,
            m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z,
        };
    }
};
}
