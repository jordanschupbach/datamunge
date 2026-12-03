/** @file functional_grid.c
 *  @brief Trapezoidal quadrature weights on a common functional grid. */
#include "functional_grid.h"

#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

datamunge_status datamunge_fda_detail_trapezoidal_weights(const double* grid, size_t size, double* weights) {
  if (size < 2 || !isfinite(grid[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "functional grid requires at least two finite increasing points");
  if (size > SIZE_MAX / sizeof(long double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "functional grid: out of memory");
  long double* acc = (long double*)datamunge_alloc(size * sizeof(long double));
  if (!acc) return datamunge_error(DATAMUNGE_NO_MEMORY, "functional grid: out of memory");
  for (size_t j = 0; j < size; ++j) acc[j] = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 1; j < size; ++j) {
    if (!isfinite(grid[j]) || !(grid[j] > grid[j - 1])) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "functional grid points must be finite and strictly increasing");
      goto done;
    }
    const long double half_width = ((long double)grid[j] - grid[j - 1]) / 2;
    acc[j - 1] += half_width;
    acc[j] += half_width;
  }
  for (size_t j = 0; j < size; ++j) {
    if (acc[j] > DBL_MAX) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "functional grid: a quadrature weight is outside the finite range");
      goto done;
    }
    const double cast = (double)acc[j];
    if (!(cast > 0)) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "functional grid: a quadrature weight rounds to zero");
      goto done;
    }
    weights[j] = cast;
  }
done:
  datamunge_free(acc);
  return status;
}
