/* C tests for datamunge/algorithms/sundaram_sieve.h */
#include <datamunge/algorithms/sundaram_sieve.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SundaramRun r;
  const uint64_t expected[10] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
  size_t i, ok = 1;
  CHECK_OK(datamunge_algorithms_sundaram_run(29, NULL, &r));
  CHECK(r.prime_count == 10);
  for (i = 0; i < 10 && i < r.prime_count; ++i) ok &= r.primes[i] == expected[i];
  CHECK(ok);
  CHECK(r.marked_count == 15 && r.marked[4] && !r.marked[3]); /* 9 = 2*4+1 composite */
  CHECK(r.output_tests == 14 && r.steps == NULL);
  datamunge_algorithms_SundaramRun_free(&r);

  CHECK_OK(datamunge_algorithms_sundaram_trace(25, NULL, &r));
  CHECK(r.step_count == r.strikes && r.steps[0].i == 1 && r.steps[0].j == 1 && r.steps[0].index == 4);
  CHECK(r.first_marks <= r.strikes);
  datamunge_algorithms_SundaramRun_free(&r);
  datamunge_algorithms_SundaramRun_free(NULL);

  CHECK_OK(datamunge_algorithms_sundaram_run(1, NULL, &r));
  CHECK(r.prime_count == 0);
  CHECK_OK(datamunge_algorithms_sundaram_run(2, NULL, &r));
  CHECK(r.prime_count == 1 && r.primes[0] == 2 && r.marked == NULL);
  datamunge_algorithms_SundaramRun_free(&r);

  datamunge_algorithms_SundaramOptions o = datamunge_algorithms_SundaramOptions_default();
  CHECK(o.max_odd_cells == 10000000);
  o.max_strikes = 1;
  CHECK_STATUS(datamunge_algorithms_sundaram_run(100, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Sundaram strikes");
  CHECK_STATUS(datamunge_algorithms_sundaram_run(UINT64_MAX, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Sundaram marker geometry");
  o = datamunge_algorithms_SundaramOptions_default();
  o.max_records = 2;
  CHECK_STATUS(datamunge_algorithms_sundaram_trace(100, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Sundaram history");
  return check_finish();
}
