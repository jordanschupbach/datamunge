/** @file simplex_test.c
 *  @brief The C tableau simplex: optimum, unbounded and iteration-limit stops, history and errors. */
#include <datamunge/algorithms/simplex.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* max 3x + 5y s.t. x <= 4, 2y <= 12, 3x + 2y <= 18 -> (2, 6), value 36. */
  const double c[2] = {3, 5}, A[6] = {1, 0, 0, 2, 3, 2}, b[3] = {4, 12, 18};
  datamunge_algorithms_SimplexRun r;
  CHECK_OK(datamunge_algorithms_simplex_run(c, 2, A, b, 3, datamunge_algorithms_SimplexOptions_default(), 1, &r));
  CHECK(r.status == DATAMUNGE_ALGORITHMS_SIMPLEX_OPTIMAL && fabs(r.value - 36) < 1e-12);
  CHECK(r.x_size == 2 && fabs(r.x[0] - 2) < 1e-12 && fabs(r.x[1] - 6) < 1e-12);
  CHECK(r.history_size == r.pivots && r.pivots >= 2 && r.width == 6 && r.rows == 3);
  CHECK(r.history[0].entering == 0 && r.history[0].leaving == 2 && r.history[0].row == 0 && r.history[0].pivot == 1);
  CHECK(r.history_basis[0] == 0 && r.history_tableaux[r.history_size * 24 - 1] == r.value);
  datamunge_algorithms_SimplexRun_free(&r);
  datamunge_algorithms_SimplexRun_free(NULL);

  const double cu[1] = {1}, Au[1] = {-1}, bu[1] = {1};
  CHECK_OK(datamunge_algorithms_simplex_run(cu, 1, Au, bu, 1, datamunge_algorithms_SimplexOptions_default(), 0, &r));
  CHECK(r.status == DATAMUNGE_ALGORITHMS_SIMPLEX_UNBOUNDED && r.value == 0 && r.x == NULL && r.x_size == 0);
  datamunge_algorithms_SimplexRun_free(&r);

  datamunge_algorithms_SimplexOptions o = datamunge_algorithms_SimplexOptions_default();
  o.max_pivots = 1;
  CHECK_OK(datamunge_algorithms_simplex_run(c, 2, A, b, 3, o, 0, &r));
  CHECK(r.status == DATAMUNGE_ALGORITHMS_SIMPLEX_ITERATION_LIMIT && r.pivots == 1 && r.x[0] == 4 && r.value == 12);
  datamunge_algorithms_SimplexRun_free(&r);
  CHECK_OK(datamunge_algorithms_simplex_run(NULL, 0, NULL, NULL, 0, datamunge_algorithms_SimplexOptions_default(), 1, &r));
  CHECK(r.status == DATAMUNGE_ALGORITHMS_SIMPLEX_OPTIMAL && r.x_size == 0 && r.value == 0);
  datamunge_algorithms_SimplexRun_free(&r);

  o = datamunge_algorithms_SimplexOptions_default();
  o.tolerance = 0;
  CHECK_STATUS(datamunge_algorithms_simplex_run(c, 2, A, b, 3, o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simplex: shape/tolerance");
  const double bn[3] = {4, -1, 18};
  CHECK_STATUS(datamunge_algorithms_simplex_run(c, 2, A, bn, 3, datamunge_algorithms_SimplexOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simplex: constraint shape/rhs");
  o = datamunge_algorithms_SimplexOptions_default();
  o.max_cells = 23;
  CHECK_STATUS(datamunge_algorithms_simplex_run(c, 2, A, b, 3, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "simplex: tableau policy");
  o.max_cells = 0;
  o.max_history_values = 30;
  CHECK_STATUS(datamunge_algorithms_simplex_run(c, 2, A, b, 3, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "simplex: history");
  return check_finish();
}
