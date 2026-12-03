/** @file neville_test.c
 *  @brief C tests for Neville interpolation. */
#include <datamunge/algorithms/neville.h>

#include "../check.h"

int main(void) {
  const double xs[3] = {0, 1, 3}, ys[3] = {1, 2, 10}; /* y = x^2 + 1 */
  datamunge_algorithms_NevilleAnalysis a;
  CHECK_OK(datamunge_algorithms_neville_analyze(xs, 3, ys, 3, 2.0, 0, &a));
  CHECK_NEAR(a.value, 5.0, 1e-14);
  CHECK(a.nodes == 3 && a.updates == 3 && a.widened_updates == 0);
  CHECK_OK(datamunge_algorithms_neville_analyze(xs, 0, ys, 0, 2.0, 0, &a));
  CHECK(a.value == 0 && a.updates == 0);
  datamunge_algorithms_NevilleTrace t;
  CHECK_OK(datamunge_algorithms_neville_trace(xs, 3, ys, 3, 2.0, 0, 0, &t));
  CHECK(t.captured_entries == 1 + 9 + 3);
  CHECK(t.steps[0].degree == 1 && t.steps[0].last == 2 && t.steps[2].degree == 2);
  CHECK_NEAR(t.final_working[2], 5.0, 1e-14);
  datamunge_algorithms_NevilleTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_neville_trace(xs, 3, ys, 3, 2.0, 0, 12, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Neville: complete capture policy");
  CHECK_STATUS(datamunge_algorithms_neville_analyze(xs, 3, ys, 3, 2.0, 2, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Neville: complete node policy");
  const double dup[2] = {1, 1};
  CHECK_STATUS(datamunge_algorithms_neville_analyze(dup, 2, ys, 2, 2.0, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Neville: duplicate nodes");
  CHECK_STATUS(datamunge_algorithms_neville_analyze(xs, 3, ys, 2, 2.0, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  /* widened fallback: huge abscissae overflow the double products */
  const double bx[2] = {-1e308, 1e308}, by[2] = {1e308, 1e308};
  CHECK_OK(datamunge_algorithms_neville_analyze(bx, 2, by, 2, 0.0, 0, &a));
  CHECK(a.widened_updates == 1 && a.value == 1e308);
  datamunge_algorithms_NevilleStudy s;
  CHECK_OK(datamunge_algorithms_neville_cosine_study(&s));
  CHECK(s.prefix_count == 6 && s.absolute_errors[5] < 1e-3 && s.successive_changes[0] == 0);
  CHECK_OK(datamunge_algorithms_neville_zero_sample_study(&s));
  CHECK(s.prefix_count == 2 && s.estimates[1] == 0 && s.absolute_errors[1] == .375);
  return check_finish();
}
