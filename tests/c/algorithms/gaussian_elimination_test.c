/** @file gaussian_elimination_test.c
 *  @brief C tests for datamunge/algorithms/gaussian_elimination.h.
 */
#include "../check.h"

#include <datamunge/algorithms/gaussian_elimination.h>
#include <datamunge/base/alloc.h>
#include <string.h>

int main(void) {
  double a[9], b[3];
  datamunge_algorithms_gaussian_elimination_example(a, b);
  const double* rows[3] = {a, a + 3, a + 6};
  const size_t widths[3] = {3, 3, 3};
  bool solved = false;
  double x[3];
  CHECK_OK(datamunge_algorithms_gaussian_elimination(rows, widths, 3, b, 3, &solved, x));
  CHECK(solved);
  CHECK_NEAR(x[0], 2, 1e-12);
  CHECK_NEAR(x[1], 3, 1e-12);
  CHECK_NEAR(x[2], -1, 1e-12);

  datamunge_algorithms_GaussianEliminationRun run;
  CHECK_OK(datamunge_algorithms_gaussian_elimination_solve(rows, widths, 3, b, 3, 1e-12, &run));
  CHECK(run.solved && run.accepted_pivots == 3 && run.row_order[0] == 1);
  CHECK(run.work.pivot_comparisons == 3 && run.work.eliminations == 3 && run.work.back_divisions == 3);
  CHECK(run.initial_max == 3 && run.growth >= 1);
  datamunge_algorithms_GaussianEliminationRun_free(&run);

  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_gaussian_elimination_trace_entries(3, &entries));
  CHECK(entries == 9 + 6 + 9 * (1 + 9 + 12));
  datamunge_algorithms_GaussianEliminationTrace t;
  CHECK_OK(datamunge_algorithms_gaussian_elimination_trace(rows, widths, 3, b, 3, 1000000, 1e-12, &t));
  CHECK(t.event_count == 9);
  CHECK(strcmp(t.events[0].kind, "pivot") == 0 && strcmp(t.events[8].kind, "back") == 0);
  CHECK(t.events[8].x_size == 3 && t.events[0].x == NULL);
  CHECK(t.captured_entries <= entries);
  datamunge_algorithms_GaussianEliminationTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_gaussian_elimination_trace(rows, widths, 3, b, 3, 10, 1e-12, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gaussian whole history quota");

  const double s0[2] = {1, 2}, s1[2] = {2, 4};
  const double* singular[2] = {s0, s1};
  const size_t w2[2] = {2, 2};
  const double b2[2] = {1, 1};
  CHECK_OK(datamunge_algorithms_gaussian_elimination_solve(singular, w2, 2, b2, 2, 1e-12, &run));
  CHECK(!run.solved && run.x == NULL && run.accepted_pivots == 1);
  datamunge_algorithms_GaussianEliminationRun_free(&run);
  CHECK_STATUS(datamunge_algorithms_gaussian_elimination_solve(singular, w2, 2, b2, 1, 1e-12, &run),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian RHS length");
  CHECK_STATUS(datamunge_algorithms_gaussian_elimination_solve(singular, w2, 2, b2, 2, 0, &run),
               DATAMUNGE_INVALID_ARGUMENT);

  double* g = NULL;
  CHECK_OK(datamunge_algorithms_gaussian_elimination_growth_matrix(3, 0, &g));
  CHECK(g[0] == 1 && g[2] == 1 && g[3] == -1 && g[1] == 0 && g[8] == 1);
  datamunge_free(g);
  CHECK_STATUS(datamunge_algorithms_gaussian_elimination_growth_matrix(10, 50, &g), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_GaussianResidualSummary rs;
  CHECK_OK(datamunge_algorithms_gaussian_residual_summary(rows, widths, 3, b, 3, x, 3, &rs));
  CHECK(rs.n == 3 && rs.residual_inf < 1e-12 && rs.backward_error < 1e-15);
  CHECK(rs.matrix_inf == 6 && rs.b_inf == 11);
  datamunge_algorithms_GaussianResidualSummary_free(&rs);
  CHECK_STATUS(datamunge_algorithms_gaussian_residual_summary(rows, widths, 3, b, 3, x, 2, &rs),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian candidate length");
  return check_finish();
}
