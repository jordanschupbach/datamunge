// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file vecmath.h
 *  @brief Private compatibility vector, transform, projection, and color math for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_VECMATH_H
#define DATAMUNGE_CAD_DETAIL_VECMATH_H

#include <datamunge/base/export.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief Pi as a binary32 constant. */
#define DATAMUNGE_CAD_PI 3.14159265358979323846f
/** @brief Radians per degree. */
#define DATAMUNGE_CAD_DEG2RAD (DATAMUNGE_CAD_PI / 180.0f)
/** @brief Degrees per radian. */
#define DATAMUNGE_CAD_RAD2DEG (180.0f / DATAMUNGE_CAD_PI)

/** @brief A planar point or direction. */
typedef struct datamunge_cad_Vector2 {
  float x; /**< X component. */
  float y; /**< Y component. */
} datamunge_cad_Vector2;

/** @brief A point or direction in three dimensions. */
typedef struct datamunge_cad_Vector3 {
  float x; /**< X component. */
  float y; /**< Y component. */
  float z; /**< Z component. */
} datamunge_cad_Vector3;

/** @brief A 4x4 column-vector transform with the CAD field layout.
 *  Field names use their column-major indices, and declaration order follows rows.
 */
typedef struct datamunge_cad_Matrix {
  float m0; /**< Row 0, column 0. */
  float m4; /**< Row 0, column 1. */
  float m8; /**< Row 0, column 2. */
  float m12; /**< Row 0, column 3. */
  float m1; /**< Row 1, column 0. */
  float m5; /**< Row 1, column 1. */
  float m9; /**< Row 1, column 2. */
  float m13; /**< Row 1, column 3. */
  float m2; /**< Row 2, column 0. */
  float m6; /**< Row 2, column 1. */
  float m10; /**< Row 2, column 2. */
  float m14; /**< Row 2, column 3. */
  float m3; /**< Row 3, column 0. */
  float m7; /**< Row 3, column 1. */
  float m11; /**< Row 3, column 2. */
  float m15; /**< Row 3, column 3. */
} datamunge_cad_Matrix;

/** @brief Red, green, blue and alpha channels in bytes. */
typedef struct datamunge_cad_Color {
  unsigned char r; /**< Red channel. */
  unsigned char g; /**< Green channel. */
  unsigned char b; /**< Blue channel. */
  unsigned char a; /**< Opacity channel. */
} datamunge_cad_Color;

/** @brief Adds corresponding vector components.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Add(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  const datamunge_cad_Vector3 result = {a.x + b.x, a.y + b.y, a.z + b.z};
  return result;
}

/** @brief Subtracts the second vector from the first.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Subtract(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  const datamunge_cad_Vector3 result = {a.x - b.x, a.y - b.y, a.z - b.z};
  return result;
}

/** @brief Multiplies every vector component by the scalar.
 *  @param v Input vector.
 *  @param s Scale factor.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Scale(datamunge_cad_Vector3 v, float s) {
  const datamunge_cad_Vector3 result = {v.x * s, v.y * s, v.z * s};
  return result;
}

/** @brief Returns the three-dimensional dot product.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Vector3DotProduct(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/** @brief Returns the right-handed cross product.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3CrossProduct(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  const datamunge_cad_Vector3 result = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  return result;
}

/** @brief Returns the Euclidean norm.
 *  @param v Input vector.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Vector3Length(datamunge_cad_Vector3 v) {
  return sqrtf(datamunge_cad_Vector3DotProduct(v, v));
}

/** @brief Normalizes a nonzero vector. A vector with zero computed length is returned unchanged.
 *  @param v Input vector.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Normalize(datamunge_cad_Vector3 v) {
  float len = datamunge_cad_Vector3Length(v);
  if (len == 0.0f) return v;
  return datamunge_cad_Vector3Scale(v, 1.0f / len);
}

/** @brief Returns the Euclidean distance between two points.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Vector3Distance(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  return datamunge_cad_Vector3Length(datamunge_cad_Vector3Subtract(b, a));
}

/** @brief Returns the componentwise minimum, using the C floating-point minimum rules.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Min(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  const datamunge_cad_Vector3 result = {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
  return result;
}

/** @brief Returns the componentwise maximum, using the C floating-point maximum rules.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Max(datamunge_cad_Vector3 a, datamunge_cad_Vector3 b) {
  const datamunge_cad_Vector3 result = {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
  return result;
}

/** @brief Interpolates from the first scalar to the second, with an unclamped interpolation parameter.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @param t Interpolation parameter, with zero at the first scalar and one at the second.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Lerp(float a, float b, float t) {
  return a + (b - a) * t;
}

/** @brief Rotates a vector using Rodrigues' formula and a normalized axis.
 *  @param v Input vector.
 *  @param axis Rotation axis, normalized before applying the rotation.
 *  @param angle Angle or angles in radians.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3RotateByAxisAngle(datamunge_cad_Vector3 v, datamunge_cad_Vector3 axis, float angle) {
  axis = datamunge_cad_Vector3Normalize(axis);
  float s = sinf(angle), c = cosf(angle);
  datamunge_cad_Vector3 term1 = datamunge_cad_Vector3Scale(v, c);
  datamunge_cad_Vector3 term2 = datamunge_cad_Vector3Scale(datamunge_cad_Vector3CrossProduct(axis, v), s);
  datamunge_cad_Vector3 term3 = datamunge_cad_Vector3Scale(axis, datamunge_cad_Vector3DotProduct(axis, v) * (1.0f - c));
  return datamunge_cad_Vector3Add(datamunge_cad_Vector3Add(term1, term2), term3);
}

/** @brief Applies the matrix to an affine point with homogeneous coordinate one.
 *  @param v Input vector.
 *  @param m Input transform.
 *  @return The resulting vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3 datamunge_cad_Vector3Transform(datamunge_cad_Vector3 v, datamunge_cad_Matrix m) {
  const datamunge_cad_Vector3 result = {
      m.m0 * v.x + m.m4 * v.y + m.m8 * v.z + m.m12,
      m.m1 * v.x + m.m5 * v.y + m.m9 * v.z + m.m13,
      m.m2 * v.x + m.m6 * v.y + m.m10 * v.z + m.m14,
  };
  return result;
}

/** @brief Subtracts the second two-dimensional vector from the first.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The resulting planar vector.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector2 datamunge_cad_Vector2Subtract(datamunge_cad_Vector2 a, datamunge_cad_Vector2 b) {
  const datamunge_cad_Vector2 result = {a.x - b.x, a.y - b.y};
  return result;
}

/** @brief Returns the two-dimensional dot product.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Vector2DotProduct(datamunge_cad_Vector2 a, datamunge_cad_Vector2 b) {
  return a.x * b.x + a.y * b.y;
}

/** @brief Returns the Euclidean distance between two planar points.
 *  @param a First vector or scalar.
 *  @param b Second vector or scalar.
 *  @return The computed scalar.
 */
DATAMUNGE_C_INLINE float datamunge_cad_Vector2Distance(datamunge_cad_Vector2 a, datamunge_cad_Vector2 b) {
  return sqrtf((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
}

/** @brief Returns the identity transform.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixIdentity(void) {
  const datamunge_cad_Matrix result = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  return result;
}

/** @brief Composes transforms in application order, applying left before right.
 *  @param l Transform applied first.
 *  @param r Transform applied second.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixMultiply(datamunge_cad_Matrix l, datamunge_cad_Matrix r) {
  // raylib's own convention: result = left * right, applied left-then-right
  // to a column vector (i.e. matches raylib's MatrixMultiply exactly).
  datamunge_cad_Matrix out;
  out.m0 = l.m0 * r.m0 + l.m1 * r.m4 + l.m2 * r.m8 + l.m3 * r.m12;
  out.m1 = l.m0 * r.m1 + l.m1 * r.m5 + l.m2 * r.m9 + l.m3 * r.m13;
  out.m2 = l.m0 * r.m2 + l.m1 * r.m6 + l.m2 * r.m10 + l.m3 * r.m14;
  out.m3 = l.m0 * r.m3 + l.m1 * r.m7 + l.m2 * r.m11 + l.m3 * r.m15;
  out.m4 = l.m4 * r.m0 + l.m5 * r.m4 + l.m6 * r.m8 + l.m7 * r.m12;
  out.m5 = l.m4 * r.m1 + l.m5 * r.m5 + l.m6 * r.m9 + l.m7 * r.m13;
  out.m6 = l.m4 * r.m2 + l.m5 * r.m6 + l.m6 * r.m10 + l.m7 * r.m14;
  out.m7 = l.m4 * r.m3 + l.m5 * r.m7 + l.m6 * r.m11 + l.m7 * r.m15;
  out.m8 = l.m8 * r.m0 + l.m9 * r.m4 + l.m10 * r.m8 + l.m11 * r.m12;
  out.m9 = l.m8 * r.m1 + l.m9 * r.m5 + l.m10 * r.m9 + l.m11 * r.m13;
  out.m10 = l.m8 * r.m2 + l.m9 * r.m6 + l.m10 * r.m10 + l.m11 * r.m14;
  out.m11 = l.m8 * r.m3 + l.m9 * r.m7 + l.m10 * r.m11 + l.m11 * r.m15;
  out.m12 = l.m12 * r.m0 + l.m13 * r.m4 + l.m14 * r.m8 + l.m15 * r.m12;
  out.m13 = l.m12 * r.m1 + l.m13 * r.m5 + l.m14 * r.m9 + l.m15 * r.m13;
  out.m14 = l.m12 * r.m2 + l.m13 * r.m6 + l.m14 * r.m10 + l.m15 * r.m14;
  out.m15 = l.m12 * r.m3 + l.m13 * r.m7 + l.m14 * r.m11 + l.m15 * r.m15;
  return out;
}

/** @brief Builds a translation matrix from the three offsets.
 *  @param x X-axis parameter.
 *  @param y Y-axis parameter.
 *  @param z Z-axis parameter.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixTranslate(float x, float y, float z) {
  datamunge_cad_Matrix m = datamunge_cad_MatrixIdentity();
  m.m12 = x;
  m.m13 = y;
  m.m14 = z;
  return m;
}

/** @brief Builds a scale matrix from the independent axis factors.
 *  @param x X-axis parameter.
 *  @param y Y-axis parameter.
 *  @param z Z-axis parameter.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixScale(float x, float y, float z) {
  datamunge_cad_Matrix m = datamunge_cad_MatrixIdentity();
  m.m0 = x;
  m.m5 = y;
  m.m10 = z;
  return m;
}

/** @brief Builds the legacy XYZ Euler rotation from angles in radians.
 *  @param angle Angle or angles in radians.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixRotateXYZ(datamunge_cad_Vector3 angle) {
  datamunge_cad_Matrix result = datamunge_cad_MatrixIdentity();
  float cx = cosf(-angle.x), sx = sinf(-angle.x);
  float cy = cosf(-angle.y), sy = sinf(-angle.y);
  float cz = cosf(-angle.z), sz = sinf(-angle.z);
  result.m0 = cy * cz;
  result.m1 = (sx * sy * cz) + (cx * sz);
  result.m2 = -(cx * sy * cz) + (sx * sz);
  result.m4 = -cy * sz;
  result.m5 = -(sx * sy * sz) + (cx * cz);
  result.m6 = (cx * sy * sz) + (sx * cz);
  result.m8 = sy;
  result.m9 = -sx * cy;
  result.m10 = cx * cy;
  return result;
}

/** @brief Computes the adjugate inverse, scaling the adjugate by zero for a zero determinant.
 *  @param m Input transform.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixInvert(datamunge_cad_Matrix m) {
  float a00 = m.m0, a01 = m.m1, a02 = m.m2, a03 = m.m3;
  float a10 = m.m4, a11 = m.m5, a12 = m.m6, a13 = m.m7;
  float a20 = m.m8, a21 = m.m9, a22 = m.m10, a23 = m.m11;
  float a30 = m.m12, a31 = m.m13, a32 = m.m14, a33 = m.m15;

  float b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
  float b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  float b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  float b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  float b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
  float b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;

  float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  float inv_det = (det == 0.0f) ? 0.0f : 1.0f / det;

  datamunge_cad_Matrix out;
  out.m0 = (a11 * b11 - a12 * b10 + a13 * b09) * inv_det;
  out.m1 = (-a01 * b11 + a02 * b10 - a03 * b09) * inv_det;
  out.m2 = (a31 * b05 - a32 * b04 + a33 * b03) * inv_det;
  out.m3 = (-a21 * b05 + a22 * b04 - a23 * b03) * inv_det;
  out.m4 = (-a10 * b11 + a12 * b08 - a13 * b07) * inv_det;
  out.m5 = (a00 * b11 - a02 * b08 + a03 * b07) * inv_det;
  out.m6 = (-a30 * b05 + a32 * b02 - a33 * b01) * inv_det;
  out.m7 = (a20 * b05 - a22 * b02 + a23 * b01) * inv_det;
  out.m8 = (a10 * b10 - a11 * b08 + a13 * b06) * inv_det;
  out.m9 = (-a00 * b10 + a01 * b08 - a03 * b06) * inv_det;
  out.m10 = (a30 * b04 - a31 * b02 + a33 * b00) * inv_det;
  out.m11 = (-a20 * b04 + a21 * b02 - a23 * b00) * inv_det;
  out.m12 = (-a10 * b09 + a11 * b07 - a12 * b06) * inv_det;
  out.m13 = (a00 * b09 - a01 * b07 + a02 * b06) * inv_det;
  out.m14 = (-a30 * b03 + a31 * b01 - a32 * b00) * inv_det;
  out.m15 = (a20 * b03 - a21 * b01 + a22 * b00) * inv_det;
  return out;
}

/** @brief Builds a right-handed perspective projection for a symmetric OpenGL frustum.
 *  @param fovy Vertical field of view in radians.
 *  @param aspect Viewport width divided by height.
 *  @param near_plane Near clipping plane distance.
 *  @param far_plane Far clipping plane distance.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixPerspective(float fovy, float aspect, float near_plane, float far_plane) {
  float top = near_plane * tanf(fovy * 0.5f);
  float right = top * aspect;
  const datamunge_cad_Matrix m = {
      near_plane / right, 0, 0, 0,
      0, near_plane / top, 0, 0,
      0, 0, -(far_plane + near_plane) / (far_plane - near_plane),
      -(2.0f * far_plane * near_plane) / (far_plane - near_plane),
      0, 0, -1.0f, 0,
  };
  return m;
}

/** @brief Builds a right-handed orthographic projection into OpenGL normalized coordinates.
 *  @param left Left plane coordinate.
 *  @param right Right plane coordinate.
 *  @param bottom Bottom plane coordinate.
 *  @param top Top plane coordinate.
 *  @param near_plane Near clipping plane distance.
 *  @param far_plane Far clipping plane distance.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixOrtho(float left, float right, float bottom, float top, float near_plane, float far_plane) {
  const datamunge_cad_Matrix m = {
      2.0f / (right - left), 0, 0, -(right + left) / (right - left),
      0, 2.0f / (top - bottom), 0, -(top + bottom) / (top - bottom),
      0, 0, -2.0f / (far_plane - near_plane), -(far_plane + near_plane) / (far_plane - near_plane),
      0, 0, 0, 1.0f,
  };
  return m;
}

/** @brief Builds a right-handed view matrix from camera position, target, and up direction.
 *  @param eye Camera position.
 *  @param target Look-at point.
 *  @param up Up direction.
 *  @return The resulting transform.
 */
DATAMUNGE_C_INLINE datamunge_cad_Matrix datamunge_cad_MatrixLookAt(datamunge_cad_Vector3 eye, datamunge_cad_Vector3 target, datamunge_cad_Vector3 up) {
  datamunge_cad_Vector3 zaxis = datamunge_cad_Vector3Normalize(datamunge_cad_Vector3Subtract(eye, target));
  datamunge_cad_Vector3 xaxis = datamunge_cad_Vector3Normalize(datamunge_cad_Vector3CrossProduct(up, zaxis));
  datamunge_cad_Vector3 yaxis = datamunge_cad_Vector3CrossProduct(zaxis, xaxis);
  datamunge_cad_Matrix m;
  m.m0 = xaxis.x; m.m4 = xaxis.y; m.m8 = xaxis.z; m.m12 = -datamunge_cad_Vector3DotProduct(xaxis, eye);
  m.m1 = yaxis.x; m.m5 = yaxis.y; m.m9 = yaxis.z; m.m13 = -datamunge_cad_Vector3DotProduct(yaxis, eye);
  m.m2 = zaxis.x; m.m6 = zaxis.y; m.m10 = zaxis.z; m.m14 = -datamunge_cad_Vector3DotProduct(zaxis, eye);
  m.m3 = 0; m.m7 = 0; m.m11 = 0; m.m15 = 1;
  return m;
}

/** @brief Replaces alpha with opacity clamped to [0, 1] and truncated to a byte. NaN gives zero alpha.
 *  @param c Color whose RGB channels are preserved.
 *  @param alpha Replacement opacity.
 *  @return The RGB channels with the new alpha byte.
 */
DATAMUNGE_C_INLINE datamunge_cad_Color datamunge_cad_Fade(datamunge_cad_Color c, float alpha) {
  if (!(alpha >= 0.0f)) alpha = 0.0f;
  if (alpha > 1.0f) alpha = 1.0f;
  const datamunge_cad_Color result = {c.r, c.g, c.b, (unsigned char)(255.0f * alpha)};
  return result;
}

/** @brief Replaces alpha using the same opacity conversion as Fade().
 *  @param c Color whose RGB channels are preserved.
 *  @param alpha Replacement opacity.
 *  @return The RGB channels with the new alpha byte.
 */
DATAMUNGE_C_INLINE datamunge_cad_Color datamunge_cad_ColorAlpha(datamunge_cad_Color c, float alpha) {
  return datamunge_cad_Fade(c, alpha);
}

/** @brief Applies only the linear part of a matrix to a direction.
 *  @param v Input direction.
 *  @param m Input transform.
 *  @return The direction transformed without its translation.
 */
DATAMUNGE_C_INLINE datamunge_cad_Vector3
datamunge_cad_Vector3TransformDirection(datamunge_cad_Vector3 v, datamunge_cad_Matrix m) {
  const datamunge_cad_Vector3 result = {
      m.m0 * v.x + m.m4 * v.y + m.m8 * v.z,
      m.m1 * v.x + m.m5 * v.y + m.m9 * v.z,
      m.m2 * v.x + m.m6 * v.y + m.m10 * v.z,
  };
  return result;
}

DATAMUNGE_C_END

#endif
