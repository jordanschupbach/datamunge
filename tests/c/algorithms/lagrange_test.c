/** @file lagrange_test.c
 *  @brief C tests for Lagrange interpolation. */
#include <datamunge/algorithms/lagrange.h>
#include <math.h>
#include "../check.h"

int main(void) {
  const double xs[] = {0, 1, 2}, ys[] = {1, 3, 7}; /* y = x^2 + x + 1 */
  datamunge_algorithms_LagrangeAnalysis a;
  CHECK_OK(datamunge_algorithms_lagrange_analyze(xs, 3, ys, 3, 3.0, &a));
  CHECK(a.value == 13.0);
  CHECK(a.work.terms == 3 && a.work.ratio_evaluations == 6 && a.work.term_multiplications == 6 && a.work.sum_additions == 3);
  CHECK_OK(datamunge_algorithms_lagrange_analyze(xs, 3, ys, 3, 0.5, &a));
  CHECK_NEAR(a.value, 1.75, 1e-15);
  CHECK_OK(datamunge_algorithms_lagrange_analyze(NULL, 0, NULL, 0, 1.0, &a));
  CHECK(a.value == 0.0);

  datamunge_algorithms_LagrangeTrace t;
  CHECK_OK(datamunge_algorithms_lagrange_trace(xs, 3, ys, 3, 3.0, 1000000, &t));
  CHECK(t.value == 13.0 && t.factor_count == 6 && t.term_count == 3 && t.captured_entries == 15);
  CHECK(t.factors[0].term_index == 0 && t.factors[0].excluded_node == 1 && t.factors[0].term_before == 1.0);
  CHECK(!t.factors[0].widened_differences && t.terms[2].sum_after == 13.0);
  datamunge_algorithms_LagrangeTrace_free(&t);
  CHECK(t.factors == NULL);
  CHECK_STATUS(datamunge_algorithms_lagrange_trace(xs, 3, ys, 3, 3.0, 14, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lagrange trace quota");

  const double wide[] = {-1.5e308, 1.5e308}, wy[] = {1, 2};
  CHECK_OK(datamunge_algorithms_lagrange_trace(wide, 2, wy, 2, 0.0, 0, &t));
  CHECK(t.factors[0].widened_differences);
  CHECK_NEAR(t.value, 1.5, 1e-15);
  datamunge_algorithms_LagrangeTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_lagrange_analyze(xs, 3, ys, 2, 1.0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lagrange shape/query");
  CHECK_STATUS(datamunge_algorithms_lagrange_analyze(xs, 3, ys, 3, NAN, &a), DATAMUNGE_INVALID_ARGUMENT);
  const double dup[] = {1, 1};
  CHECK_STATUS(datamunge_algorithms_lagrange_analyze(dup, 2, wy, 2, 0.0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lagrange duplicate node");
  const double inf[] = {1, INFINITY};
  CHECK_STATUS(datamunge_algorithms_lagrange_analyze(inf, 2, wy, 2, 0.0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lagrange finite data");
  const double close[] = {0, 1e-300}, big[] = {1e300, 1e300};
  CHECK_STATUS(datamunge_algorithms_lagrange_analyze(close, 2, big, 2, 1.0, &a), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Lagrange nonfinite intermediate");
  datamunge_algorithms_LagrangeTrace_free(NULL);
  return check_finish();
}
