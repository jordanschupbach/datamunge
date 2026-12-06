/** @file math_impl.h
 *  @brief Shared internal kernels for fixed CAD transforms and their C++ value adapters.
 */
#ifndef DATAMUNGE_CAD_MATH_IMPL_H
#define DATAMUNGE_CAD_MATH_IMPL_H

#include <datamunge/cad/math.h>

/** @brief Multiplies row-major matrices into disjoint output storage. */
static inline void
multiply_transform(const double a[4][4], const double b[4][4], double out[4][4]) {
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = 0; j < 4; ++j) {
      double sum = 0.0;
      for (size_t k = 0; k < 4; ++k)
        sum += a[i][k] * b[k][j];
      out[i][j] = sum;
    }
  }
}

/** @brief Applies the upper three rows of an affine transform to a point. */
static inline datamunge_cad_Vec3d transform_point(const double m[4][4], datamunge_cad_Vec3d p) {
  const datamunge_cad_Vec3d result = {
      m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
      m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
      m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
  return result;
}

/** @brief Applies the upper three rows of an affine transform to a vector. */
static inline datamunge_cad_Vec3d transform_vector(const double m[4][4], datamunge_cad_Vec3d v) {
  const datamunge_cad_Vec3d result = {
      m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
      m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
      m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
  return result;
}

#endif
