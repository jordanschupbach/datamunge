/** @file interpolation.h
 *  @brief Polynomial interpolation through n points (Lagrange basis and Newton divided differences).
 *
 *  Results are ascending, trimmed coefficient arrays (see polynomial.h) of length at most n,
 *  written to a caller buffer of capacity n.
 *
 *  C++: datamunge/algebra/interpolation.hpp wraps this API (lagrange_interpolate,
 *  newton_interpolate).
 */
#ifndef DATAMUNGE_ALGEBRA_INTERPOLATION_H
#define DATAMUNGE_ALGEBRA_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The polynomial of degree < n through (xs[i], ys[i]) via Lagrange's basis formula (O(n^2)).
 *  @param xs Abscissae.  @param nx Their number.  @param ys Ordinates.  @param ny Their number.
 *  @param out Receives the coefficients (capacity nx).  @param out_size Receives their number.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("xs/ys must be the same nonzero size" or
 *          "xs must not contain duplicate values"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_lagrange_interpolate(const double* xs, size_t nx,
                                                                        const double* ys, size_t ny, double* out,
                                                                        size_t* out_size);

/** @brief The same polynomial via Newton's divided differences, expanded to the standard basis.
 *  @param xs Abscissae.  @param nx Their number.  @param ys Ordinates.  @param ny Their number.
 *  @param out Receives the coefficients (capacity nx).  @param out_size Receives their number.
 *  @return DATAMUNGE_INVALID_ARGUMENT as for datamunge_algebra_lagrange_interpolate();
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_newton_interpolate(const double* xs, size_t nx, const double* ys,
                                                                      size_t ny, double* out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_INTERPOLATION_H */
