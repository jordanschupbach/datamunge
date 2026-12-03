/* C tests for datamunge/algorithms/hits.h */
#include "../check.h"
#include <datamunge/algorithms/hits.h>

int main(void) {
  /* star: 0 -> 1, 0 -> 2; vertex 0 is the only hub, 1 and 2 share authority */
  const size_t edges[] = {0, 1, 0, 2};
  const size_t bad[] = {0, 3};
  datamunge_algorithms_HitsOptions none = {0, 0, 0};
  datamunge_algorithms_HitsOptions cap = {0, 0, 7};
  datamunge_algorithms_HitsRun r;
  datamunge_algorithms_HitsTrace t;
  CHECK_OK(datamunge_algorithms_hits_run(3, edges, 2, 1e-12, 1000, none, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_HITS_STOP_TOLERANCE && r.has_step && r.iterations == 2);
  CHECK_NEAR(r.hubs[0], 1.0, 1e-15);
  CHECK(r.hubs[1] == 0.0 && r.hubs[2] == 0.0);
  CHECK_NEAR(r.authorities[1], sqrt(0.5), 1e-15);
  CHECK(r.authorities[0] == 0.0 && r.authorities[1] == r.authorities[2]);
  CHECK(r.work.authority_edges == 4 && r.work.hub_edges == 4 && r.work.change_vertices == 6);
  datamunge_algorithms_HitsRun_free(&r);
  CHECK_OK(datamunge_algorithms_hits_run(3, edges, 2, 1e-12, 1, none, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_HITS_STOP_ITERATION_LIMIT && r.iterations == 1);
  datamunge_algorithms_HitsRun_free(&r);
  CHECK_OK(datamunge_algorithms_hits_run(3, edges, 2, 1e-12, 0, none, &r));
  CHECK(!r.has_step && r.iterations == 0 && r.last_change == 0.0);
  CHECK_NEAR(r.hubs[0], 1 / sqrt(3.0), 1e-15);
  datamunge_algorithms_HitsRun_free(&r);
  CHECK_OK(datamunge_algorithms_hits_trace(3, edges, 2, 1e-12, 1000, none, &t));
  CHECK(t.step_count == 2 && t.captured_entries == 6 + 2 * 13);
  CHECK(t.steps[0].iteration == 1 && t.initial_hubs[0] == t.initial_authorities[2]);
  CHECK_NEAR(t.step_values[1], 1 / sqrt(3.0), 1e-15); /* raw authority of vertex 1 */
  datamunge_algorithms_HitsTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_hits_trace(3, edges, 2, 1e-12, 1000, cap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "HITS policy limit");
  CHECK_STATUS(datamunge_algorithms_hits_run(3, bad, 1, 1e-12, 10, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HITS endpoint");
  CHECK_STATUS(datamunge_algorithms_hits_run(3, edges, 2, 0.0, 10, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HITS tolerance");
  return check_finish();
}
