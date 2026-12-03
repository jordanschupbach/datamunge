/** @file dinic_test.c
 *  @brief C tests for Dinic maximum flow (datamunge/algorithms/dinic.h). */
#include <datamunge/algorithms/dinic.h>

#include "../check.h"

int main(void) {
  /* CLRS-style network: max flow 23. */
  const datamunge_algorithms_FlowEdge e[9] = {{0, 1, 16}, {0, 2, 13}, {1, 3, 12}, {2, 1, 4}, {2, 4, 14},
                                              {3, 2, 9},  {3, 5, 20}, {4, 3, 7},  {4, 5, 4}};
  datamunge_algorithms_MaxFlowResult r;
  CHECK_OK(datamunge_algorithms_dinic_max_flow(6, e, 9, 0, 5, &r));
  CHECK(r.max_flow == 23.0 && r.edge_count == 9);
  for (size_t i = 0; i < 9; ++i) CHECK(r.edge_flow[i] >= 0 && r.edge_flow[i] <= e[i].capacity);
  CHECK(r.min_cut_size > 0 && r.min_cut_source_side[0] == 0);

  datamunge_algorithms_FlowCertificate c;
  CHECK_OK(datamunge_algorithms_max_flow_certificate(6, e, 9, 0, 5, r.max_flow, r.edge_flow, r.edge_count,
                                                    r.min_cut_source_side, r.min_cut_size, 0, &c));
  CHECK(c.feasible && c.cut_separates && c.optimal_within_tolerance);
  CHECK(c.cut_capacity == 23.0 && c.duality_gap == 0.0 && c.source_net_flow == 23.0 && c.sink_net_flow == 23.0);
  CHECK(c.crossing_count > 0);
  datamunge_algorithms_FlowCertificate_free(&c);
  const size_t dup[2] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_max_flow_certificate(6, e, 9, 0, 5, r.max_flow, r.edge_flow, r.edge_count, dup, 2,
                                                        0, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flow certificate: invalid/duplicate cut vertex");
  CHECK_STATUS(datamunge_algorithms_max_flow_certificate(6, e, 9, 0, 5, r.max_flow, r.edge_flow, 8, dup, 1, 0, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flow certificate: invalid controls/result");
  datamunge_algorithms_MaxFlowResult_free(&r);

  datamunge_algorithms_DinicTrace t;
  CHECK_OK(datamunge_algorithms_dinic_max_flow_trace(6, e, 9, 0, 5, 0, &t));
  CHECK(t.result.max_flow == 23.0 && t.network.edge_count == 9);
  CHECK(t.phase_count == t.work.bfs_calls && t.work.blocking_phases + 1 == t.work.bfs_calls);
  CHECK(t.augmentation_count == t.work.augmentations && t.path_arc_count == t.work.path_arc_updates);
  CHECK(t.phases[t.phase_count - 1].sink_level == 6);
  CHECK(t.levels[0] == 0); /* source level in the first phase */
  double total = 0;
  for (size_t i = 0; i < t.augmentation_count; ++i) total += t.augmentations[i].amount;
  CHECK(total == 23.0);
  datamunge_algorithms_DinicTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_dinic_max_flow_trace(6, e, 9, 0, 5, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Dinic: actual history entry cap exceeded");

  CHECK_STATUS(datamunge_algorithms_dinic_max_flow(6, e, 9, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Dinic: distinct valid terminals required");
  const datamunge_algorithms_FlowEdge bad[1] = {{0, 1, -1}};
  CHECK_STATUS(datamunge_algorithms_dinic_max_flow(2, bad, 1, 0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Dinic: invalid finite capacity edge");

  datamunge_algorithms_FlowNetwork g;
  CHECK_OK(datamunge_algorithms_dinic_disjoint_paths(3, 2, 1.5, 0, &g));
  CHECK(g.vertex_count == 5 && g.edge_count == 6 && g.source == 0 && g.sink == 1);
  CHECK(g.edges[0].from == 0 && g.edges[0].to == 2 && g.edges[1].from == 2 && g.edges[1].to == 1);
  CHECK_OK(datamunge_algorithms_dinic_max_flow(g.vertex_count, g.edges, g.edge_count, 0, 1, &r));
  CHECK(r.max_flow == 4.5);
  datamunge_algorithms_MaxFlowResult_free(&r);
  datamunge_algorithms_FlowNetwork_free(&g);
  CHECK_OK(datamunge_algorithms_dinic_staircase_paths(3, 0, &g));
  CHECK(g.edge_count == 6 && g.vertex_count == 5);
  datamunge_algorithms_FlowNetwork_free(&g);
  CHECK_STATUS(datamunge_algorithms_dinic_staircase_paths(3, 5, &g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "flow paths: complete network count limit");
  CHECK_STATUS(datamunge_algorithms_dinic_disjoint_paths(3, 0, 1, 0, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flow paths: invalid length/capacity");
  return check_finish();
}
