/** @file gauss_jordan_test.c
 *  @brief C tests for Gauss-Jordan reduction, traces and inverse residuals. */
#include <datamunge/algorithms/gauss_jordan.h>
#include "../check.h"

int main(void) {
  const double r0[2] = {2, 1}, r1[2] = {1, 3};
  const double* rows[2] = {r0, r1};
  const size_t widths[2] = {2, 2};
  const double b[2] = {3, 5};
  datamunge_algorithms_GaussJordanRun run;
  CHECK_OK(datamunge_algorithms_gauss_jordan_solve(rows, widths, 2, b, 2, 1e-12, &run));
  CHECK(run.solved && run.accepted_pivots == 2);
  CHECK_NEAR(run.x[0], 0.8, 1e-15);
  CHECK_NEAR(run.x[1], 1.4, 1e-15);
  CHECK_NEAR(run.inverse[0], 0.6, 1e-15);
  CHECK_NEAR(run.inverse[1], -0.2, 1e-15);
  CHECK_NEAR(run.inverse[3], 0.4, 1e-15);
  CHECK(run.work.identity_diagonal_writes == 2 && run.work.normalizations == 2 && run.work.eliminations == 2);
  CHECK(run.work.a_updates == 4 && run.work.pivot_comparisons == 1 && run.work.row_swaps == 0);
  CHECK(run.reduced[0] == 1.0 && run.reduced[1] == 0.0);
  datamunge_algorithms_GaussJordanRun_free(&run);
  CHECK(run.x == NULL);

  /* singular: rejection keeps the partial state */
  const double s1[2] = {2, 4};
  const double* srows[2] = {r0, s1};
  const double sb[2] = {1, 1};
  const double sr0[2] = {1, 2};
  srows[0] = sr0;
  CHECK_OK(datamunge_algorithms_gauss_jordan_solve(srows, widths, 2, sb, 2, 1e-12, &run));
  CHECK(!run.solved && run.x == NULL && run.inverse == NULL && run.accepted_pivots == 1);
  CHECK(run.row_order[0] == 1 && run.row_order[1] == 0 && run.work.row_swaps == 1);
  datamunge_algorithms_GaussJordanRun_free(&run);

  CHECK_OK(datamunge_algorithms_gauss_jordan_solve(NULL, NULL, 0, NULL, 0, 1e-12, &run));
  CHECK(run.solved && run.n == 0);
  datamunge_algorithms_GaussJordanRun_free(&run);

  CHECK_STATUS(datamunge_algorithms_gauss_jordan_solve(rows, widths, 2, b, 1, 1e-12, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gauss-Jordan RHS length");
  const size_t bad_widths[2] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_gauss_jordan_solve(rows, bad_widths, 2, b, 2, 1e-12, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gauss-Jordan square shape");
  CHECK_STATUS(datamunge_algorithms_gauss_jordan_solve(rows, widths, 2, b, 2, 0.0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gauss-Jordan positive finite cutoff");
  const double big0[2] = {1e-300, 1e300}, big1[2] = {1e-300, 1e-300};
  const double* brows[2] = {big0, big1};
  CHECK_STATUS(datamunge_algorithms_gauss_jordan_solve(brows, widths, 2, b, 2, 1e-320, &run), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Gauss-Jordan nonfinite stored arithmetic");

  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_gauss_jordan_trace_entries(2, &entries));
  CHECK(entries == 4 + 4 + 6 * (1 + 8 + 8));
  CHECK_OK(datamunge_algorithms_gauss_jordan_trace_entries(0, &entries));
  CHECK(entries == 0);
  CHECK_STATUS(datamunge_algorithms_gauss_jordan_trace_entries((size_t)1 << 32, &entries), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_GaussJordanTrace t;
  CHECK_OK(datamunge_algorithms_gauss_jordan_trace(rows, widths, 2, b, 2, 0, 1e-12, &t));
  CHECK(t.event_count == 6 && t.run.solved);
  CHECK(strcmp(t.events[0].kind, "pivot") == 0 && strcmp(t.events[1].kind, "normalize") == 0 &&
        strcmp(t.events[2].kind, "eliminate") == 0);
  CHECK(t.events[1].matrix[0] == 1.0 && t.events[1].value == 2.0);
  CHECK(t.captured_entries == 4 + 4 + 6 * (1 + 8 + 8));
  CHECK(t.input[3] == 3.0 && t.rhs[1] == 5.0);
  datamunge_algorithms_GaussJordanTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_gauss_jordan_trace(rows, widths, 2, b, 2, 10, 1e-12, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gauss-Jordan whole history quota");

  const double i0[2] = {0.6, -0.2}, i1[2] = {-0.2, 0.4};
  const double* inv[2] = {i0, i1};
  datamunge_algorithms_InverseResidualSummary s;
  CHECK_OK(datamunge_algorithms_inverse_residual_summary(rows, widths, 2, inv, widths, 2, 1000000, &s));
  CHECK(s.n == 2);
  CHECK(fabsl(s.left_product[0] - 1.0L) < 1e-15L && fabsl(s.left_product[1]) < 1e-15L);
  CHECK(s.left_error_inf < 1e-15L && s.right_error_inf < 1e-15L);
  CHECK(s.a_inf == 4.0L && fabsl(s.candidate_inf - 0.8L) < 1e-15L);
  datamunge_algorithms_InverseResidualSummary_free(&s);
  CHECK_STATUS(datamunge_algorithms_inverse_residual_summary(rows, widths, 2, inv, widths, 1, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Inverse candidate order");
  CHECK_STATUS(datamunge_algorithms_inverse_residual_summary(rows, widths, 2, inv, widths, 2, 11, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Inverse product quota");
  return check_finish();
}
