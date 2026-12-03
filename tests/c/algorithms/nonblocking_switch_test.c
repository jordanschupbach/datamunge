/** @file nonblocking_switch_test.c
 *  @brief C tests for two-middle-switch routing. */
#include <datamunge/algorithms/nonblocking_switch.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SwitchCall c[4];
  datamunge_algorithms_nonblocking_switch_demo_calls(c);
  const datamunge_algorithms_SwitchRouteOptions opt = {0, 0, 0};
  size_t routes[4];
  datamunge_algorithms_SwitchRouteWork w;
  CHECK_OK(datamunge_algorithms_nonblocking_switch_analyze(2, 2, c, 4, opt, routes, &w));
  CHECK(routes[0] == 0 && routes[1] == 1 && routes[2] == 0 && routes[3] == 1);
  CHECK(w.components == 1 && w.queue_pops == 4 && w.assignments == 4 && w.incidence_reads == 16);
  bool ok;
  CHECK_OK(datamunge_algorithms_nonblocking_switch_feasible(2, 2, c, 4, routes, 4, &ok));
  CHECK(ok);
  routes[1] = 0;
  CHECK_OK(datamunge_algorithms_nonblocking_switch_feasible(2, 2, c, 4, routes, 4, &ok));
  CHECK(!ok);
  CHECK_OK(datamunge_algorithms_nonblocking_switch_feasible(2, 2, c, 4, routes, 3, &ok));
  CHECK(!ok);

  datamunge_algorithms_SwitchRouteTrace t;
  CHECK_OK(datamunge_algorithms_nonblocking_switch_trace(2, 2, c, 4, opt, routes, &w, &t));
  CHECK(t.assignment_count == 4 && t.scan_count == 16 && t.captured_entries == 2 + 16 + 16);
  CHECK(t.assignments[0].component_start && t.assignments[0].parent == 4);
  datamunge_algorithms_SwitchRouteTrace_free(&t);
  const datamunge_algorithms_SwitchRouteOptions small = {0, 0, 33};
  CHECK_STATUS(datamunge_algorithms_nonblocking_switch_trace(2, 2, c, 4, small, routes, &w, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "switch routes: complete capture cap");

  /* odd cycle of length 3 cannot exist in bipartite incidence; a parallel triple exceeds degree two */
  const datamunge_algorithms_SwitchCall triple[3] = {{0, 0}, {0, 0}, {0, 0}};
  CHECK_STATUS(datamunge_algorithms_nonblocking_switch_analyze(1, 1, triple, 3, opt, routes, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "switch routes: endpoint degree exceeds two");
  const datamunge_algorithms_SwitchCall bad[1] = {{2, 0}};
  CHECK_STATUS(datamunge_algorithms_nonblocking_switch_analyze(2, 2, bad, 1, opt, routes, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "switch routes: endpoint out of range");
  const datamunge_algorithms_SwitchRouteOptions cap = {3, 0, 0};
  CHECK_STATUS(datamunge_algorithms_nonblocking_switch_analyze(2, 2, c, 4, cap, routes, &w), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_SwitchCall cyc[10];
  size_t r10[10];
  CHECK_OK(datamunge_algorithms_nonblocking_switch_cycle_calls(5, cyc));
  CHECK(cyc[9].input == 4 && cyc[9].output == 0);
  CHECK_OK(datamunge_algorithms_nonblocking_switch_analyze(5, 5, cyc, 10, opt, r10, &w));
  CHECK_OK(datamunge_algorithms_nonblocking_switch_feasible(5, 5, cyc, 10, r10, 10, &ok));
  CHECK(ok);
  CHECK_STATUS(datamunge_algorithms_nonblocking_switch_cycle_calls(1000001, cyc), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
