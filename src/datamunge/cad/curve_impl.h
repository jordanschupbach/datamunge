/** @file curve_impl.h
 *  @brief Helpers shared by native curves and C++ adapters.
 */
#ifndef DATAMUNGE_CAD_CURVE_IMPL_H
#define DATAMUNGE_CAD_CURVE_IMPL_H

#include <datamunge/cad/curve.h>

#include "math_impl.h"
#include "nurbs_impl.h"

DATAMUNGE_C_BEGIN

/** @brief Writes derivative vectors, using the conic's untranslated offset at order zero. */
DATAMUNGE_C_API void datamunge_cad_conic_derivatives_before_point_override(
    const datamunge_cad_Conic3* conic,
    double                      u,
    void*                       values,
    size_t                      count);

DATAMUNGE_C_END

/** @brief Integrates speed over the ordered endpoints using the CAD subdivision limit. */
static inline datamunge_status curve_integrate_speed(
    datamunge_cad_ScalarFn speed,
    void*                  context,
    double                 from,
    double                 to,
    double                 tolerance,
    double*                length) {
  if (to < from) {
    const double saved = from;
    from               = to;
    to                 = saved;
  }
  return datamunge_cad_adaptive_quadrature(speed, context, from, to, tolerance, 24, length, NULL);
}

/** @brief Applies a matrix to projected NURBS controls and restores the original weights. */
static inline void transform_nurbs_controls(void* points, size_t count, const double matrix[4][4]) {
  const datamunge_cad_NurbsControl control = {points, count};
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_Vec4d point = control_at(control, i);
    const datamunge_cad_Vec3d transformed =
        transform_point(matrix, datamunge_cad_Vec4d_project(point));
    put_control(points, i, datamunge_cad_Vec4d_from_weighted(transformed, point.w));
  }
}

#endif
