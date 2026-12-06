// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file vecmath.hpp
/// @brief C++ value adapters for the native CAD compatibility math.
#pragma once

#include <cmath>

#include "types.hpp"
#include "vecmath.h"

namespace datamunge::cad::detail::gfx {

inline constexpr float kPi = DATAMUNGE_CAD_PI;           ///< Pi as a binary32 constant.
inline constexpr float kDeg2Rad = DATAMUNGE_CAD_DEG2RAD; ///< Radians per degree.
inline constexpr float kRad2Deg = DATAMUNGE_CAD_RAD2DEG; ///< Degrees per radian.

/// @brief Conversion between the renderer's C++ values and corresponding C math values.
namespace vecmath_bridge {

/// @brief Converts a Vector2 to the corresponding C value.
/// @param value Source value.
/// @return The same components in the destination type.
inline datamunge_cad_Vector2 to_c(Vector2 value) {
  return {value.x, value.y};
}

/// @brief Converts a Vector2 to the corresponding C++ value.
/// @param value Source value.
/// @return The same components in the destination type.
inline Vector2 from_c(datamunge_cad_Vector2 value) {
  return {value.x, value.y};
}

/// @brief Converts a Vector3 to the corresponding C value.
/// @param value Source value.
/// @return The same components in the destination type.
inline datamunge_cad_Vector3 to_c(Vector3 value) {
  return {value.x, value.y, value.z};
}

/// @brief Converts a Vector3 to the corresponding C++ value.
/// @param value Source value.
/// @return The same components in the destination type.
inline Vector3 from_c(datamunge_cad_Vector3 value) {
  return {value.x, value.y, value.z};
}

/// @brief Converts a Color to the corresponding C value.
/// @param value Source value.
/// @return The same components in the destination type.
inline datamunge_cad_Color to_c(Color value) {
  return {value.r, value.g, value.b, value.a};
}

/// @brief Converts a Color to the corresponding C++ value.
/// @param value Source value.
/// @return The same components in the destination type.
inline Color from_c(datamunge_cad_Color value) {
  return {value.r, value.g, value.b, value.a};
}

/// @brief Converts a Matrix to the corresponding C value.
/// @param value Source value.
/// @return The same components in the destination type.
inline datamunge_cad_Matrix to_c(Matrix value) {
  return {value.m0, value.m4, value.m8, value.m12,
          value.m1, value.m5, value.m9, value.m13,
          value.m2, value.m6, value.m10, value.m14,
          value.m3, value.m7, value.m11, value.m15};
}

/// @brief Converts a Matrix to the corresponding C++ value.
/// @param value Source value.
/// @return The same components in the destination type.
inline Matrix from_c(datamunge_cad_Matrix value) {
  return {value.m0, value.m4, value.m8, value.m12,
          value.m1, value.m5, value.m9, value.m13,
          value.m2, value.m6, value.m10, value.m14,
          value.m3, value.m7, value.m11, value.m15};
}

} // namespace vecmath_bridge

/// @brief Adds corresponding vector components.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting vector.
inline Vector3 Vector3Add(Vector3 a, Vector3 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Add(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Subtracts the second vector from the first.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting vector.
inline Vector3 Vector3Subtract(Vector3 a, Vector3 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Subtract(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Multiplies every vector component by the scalar.
/// @param v Input vector.
/// @param s Scale factor.
/// @return The resulting vector.
inline Vector3 Vector3Scale(Vector3 v, float s) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Scale(vecmath_bridge::to_c(v), s));
}

/// @brief Returns the three-dimensional dot product.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The computed scalar.
inline float Vector3DotProduct(Vector3 a, Vector3 b) {
  return datamunge_cad_Vector3DotProduct(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b));
}

/// @brief Returns the right-handed cross product.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting vector.
inline Vector3 Vector3CrossProduct(Vector3 a, Vector3 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3CrossProduct(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Returns the Euclidean norm.
/// @param v Input vector.
/// @return The computed scalar.
inline float Vector3Length(Vector3 v) {
  return datamunge_cad_Vector3Length(vecmath_bridge::to_c(v));
}

/// @brief Normalizes a nonzero vector. A vector with zero computed length is returned unchanged.
/// @param v Input vector.
/// @return The resulting vector.
inline Vector3 Vector3Normalize(Vector3 v) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Normalize(vecmath_bridge::to_c(v)));
}

/// @brief Returns the Euclidean distance between two points.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The computed scalar.
inline float Vector3Distance(Vector3 a, Vector3 b) {
  return datamunge_cad_Vector3Distance(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b));
}

/// @brief Returns the componentwise minimum, using the C floating-point minimum rules.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting vector.
inline Vector3 Vector3Min(Vector3 a, Vector3 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Min(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Returns the componentwise maximum, using the C floating-point maximum rules.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting vector.
inline Vector3 Vector3Max(Vector3 a, Vector3 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Max(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Interpolates from the first scalar to the second, with an unclamped interpolation parameter.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @param t Interpolation parameter, with zero at the first scalar and one at the second.
/// @return The computed scalar.
inline float Lerp(float a, float b, float t) {
  return datamunge_cad_Lerp(a, b, t);
}

/// @brief Rotates a vector using Rodrigues' formula and a normalized axis.
/// @param v Input vector.
/// @param axis Rotation axis, normalized before applying the rotation.
/// @param angle Angle or angles in radians.
/// @return The resulting vector.
inline Vector3 Vector3RotateByAxisAngle(Vector3 v, Vector3 axis, float angle) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3RotateByAxisAngle(vecmath_bridge::to_c(v), vecmath_bridge::to_c(axis), angle));
}

/// @brief Applies the matrix to an affine point with homogeneous coordinate one.
/// @param v Input vector.
/// @param m Input transform.
/// @return The resulting vector.
inline Vector3 Vector3Transform(Vector3 v, Matrix m) {
  return vecmath_bridge::from_c(datamunge_cad_Vector3Transform(vecmath_bridge::to_c(v), vecmath_bridge::to_c(m)));
}

/// @brief Subtracts the second two-dimensional vector from the first.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The resulting planar vector.
inline Vector2 Vector2Subtract(Vector2 a, Vector2 b) {
  return vecmath_bridge::from_c(datamunge_cad_Vector2Subtract(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b)));
}

/// @brief Returns the two-dimensional dot product.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The computed scalar.
inline float Vector2DotProduct(Vector2 a, Vector2 b) {
  return datamunge_cad_Vector2DotProduct(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b));
}

/// @brief Returns the Euclidean distance between two planar points.
/// @param a First vector or scalar.
/// @param b Second vector or scalar.
/// @return The computed scalar.
inline float Vector2Distance(Vector2 a, Vector2 b) {
  return datamunge_cad_Vector2Distance(vecmath_bridge::to_c(a), vecmath_bridge::to_c(b));
}

/// @brief Returns the identity transform.
/// @return The resulting transform.
inline Matrix MatrixIdentity() {
  return vecmath_bridge::from_c(datamunge_cad_MatrixIdentity());
}

/// @brief Composes transforms in application order, applying left before right.
/// @param l Transform applied first.
/// @param r Transform applied second.
/// @return The resulting transform.
inline Matrix MatrixMultiply(Matrix l, Matrix r) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixMultiply(vecmath_bridge::to_c(l), vecmath_bridge::to_c(r)));
}

/// @brief Builds a translation matrix from the three offsets.
/// @param x X-axis parameter.
/// @param y Y-axis parameter.
/// @param z Z-axis parameter.
/// @return The resulting transform.
inline Matrix MatrixTranslate(float x, float y, float z) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixTranslate(x, y, z));
}

/// @brief Builds a scale matrix from the independent axis factors.
/// @param x X-axis parameter.
/// @param y Y-axis parameter.
/// @param z Z-axis parameter.
/// @return The resulting transform.
inline Matrix MatrixScale(float x, float y, float z) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixScale(x, y, z));
}

/// @brief Builds the legacy XYZ Euler rotation from angles in radians.
/// @param angle Angle or angles in radians.
/// @return The resulting transform.
inline Matrix MatrixRotateXYZ(Vector3 angle) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixRotateXYZ(vecmath_bridge::to_c(angle)));
}

/// @brief Computes the adjugate inverse, scaling the adjugate by zero for a zero determinant.
/// @param m Input transform.
/// @return The resulting transform.
inline Matrix MatrixInvert(Matrix m) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixInvert(vecmath_bridge::to_c(m)));
}

/// @brief Builds a right-handed perspective projection for a symmetric OpenGL frustum.
/// @param fovy Vertical field of view in radians.
/// @param aspect Viewport width divided by height.
/// @param near_plane Near clipping plane distance.
/// @param far_plane Far clipping plane distance.
/// @return The resulting transform.
inline Matrix MatrixPerspective(float fovy, float aspect, float near_plane, float far_plane) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixPerspective(fovy, aspect, near_plane, far_plane));
}

/// @brief Builds a right-handed orthographic projection into OpenGL normalized coordinates.
/// @param left Left plane coordinate.
/// @param right Right plane coordinate.
/// @param bottom Bottom plane coordinate.
/// @param top Top plane coordinate.
/// @param near_plane Near clipping plane distance.
/// @param far_plane Far clipping plane distance.
/// @return The resulting transform.
inline Matrix MatrixOrtho(float left, float right, float bottom, float top, float near_plane, float far_plane) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixOrtho(left, right, bottom, top, near_plane, far_plane));
}

/// @brief Builds a right-handed view matrix from camera position, target, and up direction.
/// @param eye Camera position.
/// @param target Look-at point.
/// @param up Up direction.
/// @return The resulting transform.
inline Matrix MatrixLookAt(Vector3 eye, Vector3 target, Vector3 up) {
  return vecmath_bridge::from_c(datamunge_cad_MatrixLookAt(vecmath_bridge::to_c(eye), vecmath_bridge::to_c(target), vecmath_bridge::to_c(up)));
}

/// @brief Replaces alpha with opacity clamped to [0, 1] and truncated to a byte. NaN gives zero alpha.
/// @param c Color whose RGB channels are preserved.
/// @param alpha Replacement opacity.
/// @return The RGB channels with the new alpha byte.
inline Color Fade(Color c, float alpha) {
  return vecmath_bridge::from_c(datamunge_cad_Fade(vecmath_bridge::to_c(c), alpha));
}

/// @brief Replaces alpha using the same opacity conversion as Fade().
/// @param c Color whose RGB channels are preserved.
/// @param alpha Replacement opacity.
/// @return The RGB channels with the new alpha byte.
inline Color ColorAlpha(Color c, float alpha) {
  return vecmath_bridge::from_c(datamunge_cad_ColorAlpha(vecmath_bridge::to_c(c), alpha));
}

} // namespace datamunge::cad::detail::gfx
