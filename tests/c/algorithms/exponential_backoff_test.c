/** @file exponential_backoff_test.c
 *  @brief C tests for datamunge/algorithms/exponential_backoff.h. */
#include <datamunge/algorithms/exponential_backoff.h>
#include <datamunge/base/alloc.h>
#include <float.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_BackoffStep s;
  CHECK_OK(datamunge_algorithms_exponential_backoff_step(3, 1, 5, .5, &s));
  CHECK(s.window == 5 && s.delay == 2.5 && s.capped && !s.scaled);
  CHECK_OK(datamunge_algorithms_exponential_backoff_step(2, 1, 30, .75, &s));
  CHECK(s.attempt == 2 && s.window == 4 && s.delay == 3 && s.scaled);
  CHECK_OK(datamunge_algorithms_exponential_backoff_step(2147483647, 1, 30, 1, &s));
  CHECK(s.window == 30 && s.capped);
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_step(-1, 1, 5, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backoff: nonnegative attempt/count required");
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_step(1, -1, 5, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backoff: finite nonnegative base and cap required");
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_step(1, 1, 5, 1.5, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backoff: finite u in [0,1] required");

  double* w = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_exponential_backoff_windows(4, 1, 5, &w, &n));
  CHECK(n == 4 && w[0] == 1 && w[1] == 2 && w[2] == 4 && w[3] == 5);
  datamunge_free(w);
  CHECK_OK(datamunge_algorithms_exponential_backoff_windows(0, 1, 5, &w, &n));
  CHECK(n == 0 && w == NULL);

  datamunge_algorithms_BackoffSchedule sch;
  const double u[] = {.25, .5, .75, 1};
  CHECK_OK(datamunge_algorithms_exponential_backoff_schedule(4, 1, 5, u, 4, &sch));
  CHECK(sch.count == 4 && sch.retry_times[1] == 1.25 && sch.total_delay == 9.25 && sch.jittered);
  datamunge_algorithms_BackoffSchedule_free(&sch);
  CHECK(sch.steps == NULL && sch.count == 0);
  CHECK_OK(datamunge_algorithms_exponential_backoff_schedule(3, 1, 5, NULL, 0, &sch));
  CHECK(sch.total_delay == 7 && !sch.jittered);
  datamunge_algorithms_BackoffSchedule_free(&sch);
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_schedule(3, 1, 5, u, 4, &sch), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backoff: explicit uniforms must match N");
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_schedule(3, DBL_MAX, DBL_MAX, NULL, 0, &sch), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "backoff: cumulative idle wait exceeds finite capacity");

  CHECK_OK(datamunge_algorithms_exponential_backoff_seeded(8, 1, 30, DATAMUNGE_ALGORITHMS_BACKOFF_DEFAULT_SEED, &sch));
  CHECK(sch.count == 8 && sch.jittered);
  CHECK_NEAR(sch.steps[0].delay, 0.474259, 1e-6);
  CHECK_NEAR(sch.steps[1].delay, 0.329695, 1e-6);
  for (size_t i = 0; i < sch.count; ++i) CHECK(sch.steps[i].u >= 0 && sch.steps[i].u < 1);
  datamunge_algorithms_BackoffSchedule_free(&sch);
  CHECK_OK(datamunge_algorithms_exponential_backoff_seeded(0, 1, 30, 7, &sch));
  CHECK(sch.count == 0 && sch.jittered);
  CHECK_STATUS(datamunge_algorithms_exponential_backoff_seeded(1, 1, 30, 0, &sch), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backoff: nonzero xorshift seed required");
  datamunge_algorithms_BackoffSchedule_free(NULL);
  return check_finish();
}
