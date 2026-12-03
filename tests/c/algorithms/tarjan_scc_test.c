/* C tests for datamunge/algorithms/tarjan_scc.h */
#include <datamunge/algorithms/tarjan_scc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1 -> 2 -> 0, 2 -> 3, 3 -> 3 */
  const int r0[1] = {1}, r1[1] = {2}, r2[2] = {0, 3}, r3[1] = {3};
  const int* rows[4] = {r0, r1, r2, r3};
  const size_t sizes[4] = {1, 1, 2, 1};
  datamunge_algorithms_TarjanSCCAdjacency adj = {rows, sizes, 4};
  datamunge_algorithms_TarjanSCCRun r;
  CHECK_OK(datamunge_algorithms_tarjan_scc_trace(4, adj, NULL, &r));
  CHECK(r.vertex_count == 4 && r.component_count == 2);
  CHECK(r.components[3] == 0 && r.components[0] == 1 && r.components[1] == 1 && r.components[2] == 1);
  CHECK(r.discovery[3] == 3 && r.low[2] == 0 && r.low[3] == 3);
  CHECK(r.discoveries == 4 && r.edge_visits == 5 && r.active_edge_updates == 2 && r.peak_frames == 4);
  CHECK(r.child_propagations == 3);
  CHECK(r.step_count > 0 && strcmp(r.steps[0].action, "discover") == 0 && r.steps[0].active == 1);
  datamunge_algorithms_TarjanSCCRun_free(&r);
  datamunge_algorithms_TarjanSCCRun_free(NULL);

  CHECK_OK(datamunge_algorithms_tarjan_scc_run(4, adj, NULL, &r));
  CHECK(r.steps == NULL && r.component_count == 2);
  datamunge_algorithms_TarjanSCCRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_tarjan_scc_run(3, adj, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tarjan SCC rows");
  datamunge_algorithms_TarjanSCCOptions o = datamunge_algorithms_TarjanSCCOptions_default();
  o.max_edges = 4;
  CHECK_STATUS(datamunge_algorithms_tarjan_scc_run(4, adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Tarjan SCC edges");
  o = datamunge_algorithms_TarjanSCCOptions_default();
  o.max_records = 2;
  CHECK_STATUS(datamunge_algorithms_tarjan_scc_trace(4, adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Tarjan SCC history");
  const int bad[1] = {4};
  const int* brows[4] = {r0, r1, r2, bad};
  datamunge_algorithms_TarjanSCCAdjacency badj = {brows, sizes, 4};
  CHECK_STATUS(datamunge_algorithms_tarjan_scc_run(4, badj, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tarjan SCC neighbor");
  datamunge_algorithms_TarjanSCCAdjacency empty = {NULL, NULL, 0};
  CHECK_OK(datamunge_algorithms_tarjan_scc_run(0, empty, NULL, &r));
  CHECK(r.vertex_count == 0 && r.component_count == 0);
  datamunge_algorithms_TarjanSCCRun_free(&r);
  return check_finish();
}
