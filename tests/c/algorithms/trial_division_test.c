/** @file trial_division_test.c
 *  @brief The C trial division: factorizations, counters and errors. */
#include <datamunge/algorithms/trial_division.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_TrialDivisionWork w;
  CHECK_OK(datamunge_algorithms_trial_division_work(360, 1000, &w));
  const uint64_t f360[] = {2, 2, 2, 3, 3, 5};
  int ok = w.factor_count == 6;
  for (size_t i = 0; i < 6 && ok; ++i) ok &= w.factors[i] == f360[i];
  CHECK(ok);
  /* 2: 4 tests (3 hits, 1 miss on 45); 3: 3 tests (2 hits, 1 miss on 5); stop as 5 < 5*5. */
  CHECK(w.tests == 7 && w.odd_candidates == 1);

  CHECK_OK(datamunge_algorithms_trial_division_work(1, 0, &w));
  CHECK(w.factor_count == 0 && w.tests == 0);
  CHECK_OK(datamunge_algorithms_trial_division_work(97, 1000, &w));
  CHECK(w.factor_count == 1 && w.factors[0] == 97);
  CHECK_OK(datamunge_algorithms_trial_division_work(UINT64_C(1) << 63, 1000, &w));
  CHECK(w.factor_count == 63 && w.factors[62] == 2);
  CHECK_OK(datamunge_algorithms_trial_division_work(UINT64_C(4294967291) * 3, 100000000, &w));
  CHECK(w.factor_count == 2 && w.factors[0] == 3 && w.factors[1] == UINT64_C(4294967291));

  CHECK_STATUS(datamunge_algorithms_trial_division_work(0, 1000, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trial division: zero");
  CHECK_STATUS(datamunge_algorithms_trial_division_work(360, 6, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "trial division: work limit");
  return check_finish();
}
