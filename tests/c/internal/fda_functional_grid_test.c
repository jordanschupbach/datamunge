/** @file fda_functional_grid_test.c
 *  @brief C tests for the private src/datamunge/fda/functional_grid.h. */
#include "../../../src/datamunge/fda/functional_grid.h"

#include "../check.h"

int main(void) {
  const double grid[4] = {0.0, 1.0, 3.0, 4.0};
  double w[4];
  CHECK_OK(datamunge_fda_detail_trapezoidal_weights(grid, 4, w));
  CHECK(w[0] == 0.5 && w[1] == 1.5 && w[2] == 1.5 && w[3] == 0.5);
  CHECK(w[0] + w[1] + w[2] + w[3] == 4.0); /* integrates 1 exactly */

  CHECK_STATUS(datamunge_fda_detail_trapezoidal_weights(grid, 1, w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional grid requires at least two finite increasing points");
  const double bad[3] = {0.0, 2.0, 2.0};
  CHECK_STATUS(datamunge_fda_detail_trapezoidal_weights(bad, 3, w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional grid points must be finite and strictly increasing");
  const double inf[2] = {0.0, INFINITY};
  CHECK_STATUS(datamunge_fda_detail_trapezoidal_weights(inf, 2, w), DATAMUNGE_INVALID_ARGUMENT);
  const double tiny[2] = {0.0, 4.9406564584124654e-324};
  CHECK_STATUS(datamunge_fda_detail_trapezoidal_weights(tiny, 2, w), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "functional grid: a quadrature weight rounds to zero");
  return check_finish();
}
