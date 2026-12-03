/** @file bilinear_interpolation.h
 *  @brief Checked tensor-product linear interpolation on rectangular grids.
 *
 *  Values use x-major layout: z[i * ny + j] belongs to (xs[i], ys[j]). Queries outside either
 *  axis extrapolate from the nearest end cell. Blends follow C++20 std::lerp semantics.
 *
 *  C++: datamunge/algorithms/bilinear_interpolation.hpp wraps this API.
 *
 *  Reference: Weiser and Zarantonello (1988), A note on piecewise linear and multilinear table
 *  interpolation in many dimensions, Math. Comp. 50(181).
 */
#ifndef DATAMUNGE_ALGORITHMS_BILINEAR_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_BILINEAR_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Bilinear interpolation (or extrapolation) at (x, y).
 *  @param xs Finite, strictly increasing x coordinates.
 *  @param nx Their number (at least 2).
 *  @param ys Finite, strictly increasing y coordinates.
 *  @param ny Their number (at least 2).
 *  @param z nx * ny finite samples, x-major.
 *  @param nz Number of samples.
 *  @param x Finite query abscissa.
 *  @param y Finite query ordinate.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("bilinear_interpolate: axis needs two
 *          points", "...: axes must be finite and increasing", "...: wrong grid size",
 *          "...: query must be finite", "...: nonfinite sample"); DATAMUNGE_OVERFLOW
 *          ("bilinear_interpolate: coordinate overflow", "...: value overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bilinear_interpolate(const double* xs, size_t nx,
                                                                           const double* ys, size_t ny,
                                                                           const double* z, size_t nz, double x,
                                                                           double y, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BILINEAR_INTERPOLATION_H */
