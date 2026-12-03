/** @file truncated_binary_exponential_backoff_test.c
 *  @brief The C backoff arithmetic: windows, caps, abandonment and slot mapping. */
#include <datamunge/algorithms/truncated_binary_exponential_backoff.h>
#include <math.h>

#include "../check.h"

int main(void) {
  int v = 0;
  CHECK_OK(datamunge_algorithms_contention_window(0, &v));
  CHECK(v == 1);
  CHECK_OK(datamunge_algorithms_contention_window(3, &v));
  CHECK(v == 8);
  CHECK_OK(datamunge_algorithms_contention_window(25, &v));
  CHECK(v == 1024);
  CHECK_OK(datamunge_algorithms_max_backoff_slots(3, &v));
  CHECK(v == 7);
  CHECK_OK(datamunge_algorithms_backoff_give_up(15, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_algorithms_backoff_give_up(16, &v));
  CHECK(v == 1);
  CHECK_OK(datamunge_algorithms_backoff_slot(3, 0.5, &v));
  CHECK(v == 4);
  CHECK_OK(datamunge_algorithms_backoff_slot(10, 0.9999999999999999, &v));
  CHECK(v == 1023);
  CHECK_STATUS(datamunge_algorithms_contention_window(-1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative collisions");
  CHECK_STATUS(datamunge_algorithms_backoff_give_up(-1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_backoff_slot(1, 1.0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "u outside [0,1)");
  CHECK_STATUS(datamunge_algorithms_backoff_slot(1, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_backoff_slot(-2, 0.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative collisions");
  return check_finish();
}
