/** @file frechet.h
 *  @brief Discrete Fréchet distance between two polylines (Eiter and Mannila 1994).
 *
 *  C++: datamunge/geometry/frechet.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_FRECHET_H
#define DATAMUNGE_GEOMETRY_FRECHET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The discrete Fréchet distance by the O(n*m) bottleneck dynamic program.
 *  @param p First curve.  @param n Its length.  @param q Second curve.  @param m Its length.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("discrete_frechet_distance: both curves must be
 *          non-empty"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_discrete_frechet_distance(const datamunge_geometry_Point2D* p,
                                                                             size_t n,
                                                                             const datamunge_geometry_Point2D* q,
                                                                             size_t m, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_FRECHET_H */
