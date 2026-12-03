/** @file simon_test.c
 *  @brief The C Simon simulation: period recovery, support, marginals, histories and limits. */
#include <datamunge/algorithms/simon.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SimonRun r;
  for (int n = 1; n <= 6; ++n)
    for (size_t s = 1; s < ((size_t)1 << n); ++s) {
      CHECK_OK(datamunge_algorithms_simon_run(n, s, NULL, false, &r));
      CHECK(r.recovered_period == s);
      CHECK(r.rank == n - 1 && r.amplitudes == ((size_t)1 << (2 * n)) && r.hadamard_calls == (size_t)(2 * n));
      double total = 0;
      for (size_t y = 0; y < r.probability_count; ++y) total += r.probabilities[y];
      CHECK_NEAR(total, 1.0, 1e-12);
      /* Every support string is orthogonal to s over GF(2). */
      for (size_t i = 0; i < r.observed_count; ++i) CHECK(__builtin_parity((unsigned)(r.observed_y[i] & s)) == 0);
      datamunge_algorithms_SimonRun_free(&r);
    }
  CHECK_OK(datamunge_algorithms_simon_run(3, 5, NULL, true, &r));
  CHECK(r.observed_count == 3 && r.reduction_count == 2 && r.reduction_row_count == 6);
  CHECK(r.reduction[1].row_begin == 3 && r.reduction[1].pivot_row == 1);
  datamunge_algorithms_SimonRun_free(&r);
  CHECK(r.reduction == NULL && r.probabilities == NULL);

  CHECK_STATUS(datamunge_algorithms_simon_run(0, 1, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simon: bit width");
  CHECK_STATUS(datamunge_algorithms_simon_run(16, 1, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_simon_run(3, 8, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simon: nonzero in-range period");
  CHECK_STATUS(datamunge_algorithms_simon_run(11, 1, NULL, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "simon: amplitudes");
  datamunge_algorithms_SimonOptions o = datamunge_algorithms_SimonOptions_default();
  CHECK(o.max_amplitudes == 1048576 && o.max_history_values == 1000000);
  o.max_history_values = 5;
  CHECK_STATUS(datamunge_algorithms_simon_run(3, 5, &o, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "simon: history");
  CHECK(r.observed_y == NULL);
  datamunge_algorithms_SimonRun_free(NULL);
  return check_finish();
}
