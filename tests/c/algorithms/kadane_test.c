/** @file kadane_test.c
 *  @brief C tests for the Kadane maximum-subarray API. */
#include <datamunge/algorithms/kadane.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  const int a[] = {-2, 1, -3, 4, -1, 2, 1, -5, 4};
  datamunge_algorithms_MaxSubarray r;
  CHECK_OK(datamunge_algorithms_kadane(a, 9, &r));
  CHECK(r.sum == 6.0 && r.begin == 3 && r.end == 7);
  const int neg[] = {-3, -1, -2};
  CHECK_OK(datamunge_algorithms_kadane(neg, 3, &r));
  CHECK(r.sum == -1.0 && r.begin == 1 && r.end == 2);
  CHECK_OK(datamunge_algorithms_kadane(NULL, 0, &r));
  CHECK(r.sum == 0.0 && r.begin == 0 && r.end == 0);
  const int zeros[] = {0, 0, 1};
  CHECK_OK(datamunge_algorithms_kadane(zeros, 3, &r));
  CHECK(r.begin == 0 && r.end == 3);

  datamunge_algorithms_KadaneTrace t;
  const int b[] = {-2, 3};
  CHECK_OK(datamunge_algorithms_kadane_trace(b, 2, 1000000, &t));
  CHECK(t.step_count == 2);
  CHECK(t.steps[0].action == DATAMUNGE_ALGORITHMS_KADANE_SEED && t.steps[0].best_changed);
  CHECK(t.steps[1].action == DATAMUNGE_ALGORITHMS_KADANE_RESTART);
  CHECK(t.steps[1].running_before == -2 && t.steps[1].running_after == 3);
  CHECK(t.result.sum == 3.0 && t.result.begin == 1 && t.result.end == 2);
  datamunge_algorithms_KadaneTrace_free(&t);
  CHECK(t.steps == NULL && t.step_count == 0);
  datamunge_algorithms_KadaneTrace_free(NULL);

  CHECK_OK(datamunge_algorithms_kadane_trace(NULL, 0, 1, &t));
  CHECK(t.step_count == 0 && t.result.end == 0);
  datamunge_algorithms_KadaneTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_kadane_trace(a, 9, 8, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kadane complete record ceiling");
  CHECK(t.steps == NULL);
  CHECK_OK(datamunge_algorithms_kadane_trace(a, 9, 0, &t));
  CHECK(t.step_count == 9 && t.steps[8].best_after == 6);
  datamunge_algorithms_KadaneTrace_free(&t);

  const int big[] = {INT32_MAX, INT32_MAX, INT32_MIN};
  CHECK_OK(datamunge_algorithms_kadane(big, 3, &r));
  CHECK(r.sum == 2.0 * INT32_MAX && r.end == 2);
  return check_finish();
}
