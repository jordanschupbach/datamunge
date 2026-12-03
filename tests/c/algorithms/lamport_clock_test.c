/** @file lamport_clock_test.c
 *  @brief C tests for the Lamport logical clock. */
#include <datamunge/algorithms/lamport_clock.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_LamportClock c = {0};
  datamunge_algorithms_LamportEvent e;
  CHECK_OK(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_LOCAL, 0, &e));
  CHECK(c.time == 1 && e.before == 0 && e.after == 1 && e.kind == DATAMUNGE_ALGORITHMS_LAMPORT_LOCAL);
  CHECK_OK(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_SEND, 0, &e));
  CHECK(c.time == 2 && e.after == 2);
  CHECK_OK(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE, 10, &e));
  CHECK(c.time == 11 && e.message_time == 10 && e.before == 2);
  CHECK_OK(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE, 3, NULL));
  CHECK(c.time == 12);
  CHECK_STATUS(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE, -1, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lamport negative message stamp");
  CHECK(c.time == 12);
  CHECK_STATUS(datamunge_algorithms_LamportClock_step(&c, DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE, INT64_MAX, &e),
               DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Lamport timestamp overflow");
  CHECK(c.time == 12);
  datamunge_algorithms_LamportClock top = {INT64_MAX};
  CHECK_STATUS(datamunge_algorithms_LamportClock_step(&top, DATAMUNGE_ALGORITHMS_LAMPORT_LOCAL, 0, NULL), DATAMUNGE_OVERFLOW);
  CHECK(top.time == INT64_MAX);
  return check_finish();
}
