/** @file incircle.h
 *  @brief Exact sign of the circumcircle (incircle) determinant for finite binary64 points.
 *
 *  The 48 monomials of the four-row determinant [x, y, x*x + y*y, 1] are formed from decoded
 *  dyadic coordinates and accumulated in two fixed 8448-bit magnitudes, so the sign is exact for
 *  every finite double input. No allocation, no shared state.
 *
 *  C++: datamunge/geometry/incircle.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_INCIRCLE_H
#define DATAMUNGE_GEOMETRY_INCIRCLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>

DATAMUNGE_C_BEGIN

/** @brief Exact sign of det[x, y, x*x + y*y, 1] over rows a, b, c, d.
 *
 *  For counterclockwise a, b, c: +1 means d is strictly inside their circumcircle, -1 outside,
 *  0 on it (clockwise a, b, c reverses the meaning).
 *  @param a First point.  @param b Second point.  @param c Third point.  @param d Query point.
 *  @param out Receives the sign in {-1, 0, 1}.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("incircle: nonfinite coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_incircle_sign(datamunge_geometry_Point2D a,
                                                                  datamunge_geometry_Point2D b,
                                                                  datamunge_geometry_Point2D c,
                                                                  datamunge_geometry_Point2D d, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_INCIRCLE_H */
