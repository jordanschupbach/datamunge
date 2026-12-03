/** @file orientation.h
 *  @brief Exact signs of binary64 orientation and cross-difference determinants.
 *
 *  Coordinates are decoded to exact dyadic integers and the expanded determinant is accumulated
 *  in fixed 4224-bit magnitudes, so signs are exact for every finite double input. The ratio of
 *  two exact cross differences is rounded from their three leading words.
 *
 *  C++: datamunge/geometry/orientation.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_ORIENTATION_H
#define DATAMUNGE_GEOMETRY_ORIENTATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>

DATAMUNGE_C_BEGIN

/** @brief Exact sign of (b - a) x (c - a): +1 counterclockwise, -1 clockwise, 0 collinear.
 *  @param a First point.  @param b Second point.  @param c Third point.  @param out Receives the sign.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("orientation: nonfinite coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_orientation_sign(datamunge_geometry_Point2D a,
                                                                     datamunge_geometry_Point2D b,
                                                                     datamunge_geometry_Point2D c, int* out);

/** @brief Exact sign of (b - a) x (p - q).
 *  @param a First baseline endpoint.  @param b Second baseline endpoint.
 *  @param p First difference point.  @param q Second difference point.  @param out Receives the sign.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("cross_difference_sign: nonfinite coordinate"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_cross_difference_sign(datamunge_geometry_Point2D a,
                                                                          datamunge_geometry_Point2D b,
                                                                          datamunge_geometry_Point2D p,
                                                                          datamunge_geometry_Point2D q, int* out);

/** @brief ((b - a) x (p - q)) / ((d - c) x (r - s)) from exact numerator and denominator.
 *  @param out Receives the long double quotient (exact zero numerator gives 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cross_difference_sign: nonfinite coordinate");
 *          DATAMUNGE_DOMAIN_ERROR ("cross quotient: exact zero denominator"); DATAMUNGE_OVERFLOW
 *          ("cross quotient: widened range") when the rounded quotient is infinite or zero. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_cross_difference_ratio(
    datamunge_geometry_Point2D a, datamunge_geometry_Point2D b, datamunge_geometry_Point2D p,
    datamunge_geometry_Point2D q, datamunge_geometry_Point2D c, datamunge_geometry_Point2D d,
    datamunge_geometry_Point2D r, datamunge_geometry_Point2D s, long double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_ORIENTATION_H */
