/** @file functional_grid.h
 *  @brief Private: trapezoidal quadrature weights shared by the functional models.
 *
 *  C++: functional_grid.hpp (datamunge::fda::detail::trapezoidal_weights) wraps this API. Not
 *  installed; include with a path relative to src/datamunge/fda/.
 */
#ifndef DATAMUNGE_FDA_FUNCTIONAL_GRID_H
#define DATAMUNGE_FDA_FUNCTIONAL_GRID_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Positive trapezoidal weights on a finite strictly increasing grid.
 *
 *  Weight j is half the width of each adjacent cell, accumulated in long double.
 *  @param grid At least two finite points in strictly increasing order.
 *  @param size Number of points.
 *  @param weights Receives @p size weights (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("functional grid requires at least two
 *          finite increasing points", "functional grid points must be finite and strictly
 *          increasing") or DATAMUNGE_OVERFLOW ("functional grid: a quadrature weight is outside
 *          the finite range", "functional grid: a quadrature weight rounds to zero"). */
datamunge_status datamunge_fda_detail_trapezoidal_weights(const double* grid, size_t size, double* weights);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_FUNCTIONAL_GRID_H */
