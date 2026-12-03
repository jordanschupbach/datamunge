/** @file vector_clock_test.c
 *  @brief The C vector clock: events, receives, causal order, concurrency and errors. */
#include <datamunge/algorithms/vector_clock.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  int p[3] = {0, 0, 0}, q[3] = {0, 0, 0};
  int out = -1;
  CHECK_OK(datamunge_algorithms_vc_check_size(1000000));
  CHECK_STATUS(datamunge_algorithms_vc_check_size(1000001), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "clock size");

  CHECK_OK(datamunge_algorithms_vc_event(p, 3, 0)); /* p = 1,0,0 (send) */
  CHECK_OK(datamunge_algorithms_vc_event(q, 3, 1)); /* q = 0,1,0 */
  CHECK_OK(datamunge_algorithms_vc_concurrent(p, 3, q, 3, &out));
  CHECK(out == 1);
  CHECK_OK(datamunge_algorithms_vc_receive(q, 3, 1, p, 3)); /* q = 1,2,0 */
  CHECK(q[0] == 1 && q[1] == 2 && q[2] == 0);
  CHECK_OK(datamunge_algorithms_vc_happens_before(p, 3, q, 3, &out));
  CHECK(out == 1);
  CHECK_OK(datamunge_algorithms_vc_happens_before(q, 3, p, 3, &out));
  CHECK(out == 0);
  CHECK_OK(datamunge_algorithms_vc_concurrent(p, 3, p, 3, &out));
  CHECK(out == 0);
  CHECK_OK(datamunge_algorithms_vc_concurrent(NULL, 0, NULL, 0, &out));
  CHECK(out == 0);

  CHECK_STATUS(datamunge_algorithms_vc_event(p, 3, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clock pid");
  int big[2] = {INT_MAX, 0};
  CHECK_STATUS(datamunge_algorithms_vc_event(big, 2, 0), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "clock overflow");
  int zero[2] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_vc_receive(zero, 2, 1, big, 2), DATAMUNGE_OK);
  CHECK(zero[0] == INT_MAX && zero[1] == 1);
  CHECK_STATUS(datamunge_algorithms_vc_receive(zero, 2, 0, big, 2), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_algorithms_vc_receive(zero, 2, 0, p, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clock shape/pid");
  int neg[2] = {-1, 0};
  CHECK_STATUS(datamunge_algorithms_vc_happens_before(neg, 2, zero, 2, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative clock counter");
  CHECK_STATUS(datamunge_algorithms_vc_happens_before(p, 3, zero, 2, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clock shape");
  return check_finish();
}
