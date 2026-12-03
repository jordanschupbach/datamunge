/** @file levinson_test.c
 *  @brief C tests for the Levinson recursion. */
#include <datamunge/algorithms/levinson.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include "../check.h"

int main(void) {
  const double row[] = {4, 1, 0.5}, rhs[] = {1, 2, 3};
  double x[3];
  CHECK_OK(datamunge_algorithms_levinson_solve(row, rhs, 3, x));
  for (int i = 0; i < 3; ++i) {
    double r = 0;
    for (int j = 0; j < 3; ++j) r += row[i > j ? i - j : j - i] * x[j];
    CHECK(fabs(r - rhs[i]) < 1e-12);
  }
  datamunge_algorithms_LevinsonAnalysis a;
  CHECK_OK(datamunge_algorithms_levinson_analyze(row, rhs, 3, &a));
  CHECK(a.solved && a.solution_size == 3 && a.work.completed_orders == 3 && a.work.dot_products == 9);
  CHECK(a.work.vector_updates == 15);
  datamunge_algorithms_LevinsonAnalysis_free(&a);
  const double sing[] = {1, 1, 0};
  CHECK_OK(datamunge_algorithms_levinson_analyze(sing, rhs, 3, &a));
  CHECK(!a.solved && a.breakdown_order == 2 && a.solution_size == 1);
  datamunge_algorithms_LevinsonAnalysis_free(&a);
  CHECK_STATUS(datamunge_algorithms_levinson_solve(sing, rhs, 3, x), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Levinson exact-zero leading-block breakdown");
  const double nanrow[] = {1, NAN};
  CHECK_STATUS(datamunge_algorithms_levinson_analyze(nanrow, rhs, 2, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Levinson finite input required");
  const double tiny[] = {1e-308, 1};
  CHECK_STATUS(datamunge_algorithms_levinson_analyze(tiny, rhs, 2, &a), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Levinson nonfinite recurrence arithmetic");

  datamunge_algorithms_LevinsonTrace t;
  CHECK_OK(datamunge_algorithms_levinson_trace(row, rhs, 3, 0, &t));
  CHECK(t.attempt_count == 2 && t.state_count == 3 && t.attempts[1].order == 3);
  CHECK(t.solution[3 + 2] == t.analysis.solution[2] && t.forward[0] == 0.25);
  CHECK(t.captured_entries == 6 + 2 + 4 + 7 + 10);
  datamunge_algorithms_LevinsonTrace_free(&t);
  CHECK(t.forward == NULL);
  CHECK_STATUS(datamunge_algorithms_levinson_trace(row, rhs, 3, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Levinson conservative complete quota");

  double* m = NULL;
  CHECK_OK(datamunge_algorithms_symmetric_toeplitz_matrix(row, 3, &m));
  CHECK(m[0] == 4 && m[2] == 0.5 && m[6] == 0.5 && m[4] == 4 && m[5] == 1);
  datamunge_free(m);
  datamunge_algorithms_LevinsonResidual r;
  CHECK_OK(datamunge_algorithms_levinson_residual(row, rhs, x, 3, &r));
  CHECK(r.infinity_norm < 1e-12L && r.backward_error >= 0);
  const double big[] = {1.7e308, 1.7e308};
  CHECK_STATUS(datamunge_algorithms_levinson_residual(big, big, big, 2, &r), DATAMUNGE_OK);
  datamunge_algorithms_LevinsonTrace_free(NULL);
  datamunge_algorithms_LevinsonAnalysis_free(NULL);
  return check_finish();
}
