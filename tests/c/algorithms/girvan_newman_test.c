/** @file girvan_newman_test.c
 *  @brief C tests for datamunge/algorithms/girvan_newman.h. */
#include <datamunge/algorithms/girvan_newman.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_NetworkGraph g;
  CHECK_OK(datamunge_algorithms_clique_bridge_graph(3, 3, 1, 0, &g));
  CHECK(g.vertex_count == 6 && g.edge_count == 7 && g.edges[6].first == 2 && g.edges[6].second == 3);

  datamunge_algorithms_EdgeBetweenness b;
  CHECK_OK(datamunge_algorithms_edge_betweenness(g.vertex_count, g.edges, g.edge_count, &b));
  CHECK(b.edge_count == 7 && b.path_counts_integer_guaranteed);
  /* The bridge (2,3) carries all 9 cross pairs: conventional score 9, raw 18. */
  size_t bridge = 7;
  for (size_t i = 0; i < b.edge_count; ++i)
    if (b.edges[i].first == 2 && b.edges[i].second == 3) bridge = i;
  CHECK(bridge < 7 && b.scores[bridge] == 9 && b.raw_scores[bridge] == 18);
  CHECK(b.work.source_initializations == 6 && b.work.source_slots == 36);
  datamunge_algorithms_EdgeBetweenness_free(&b);

  datamunge_algorithms_GirvanNewmanRun r;
  CHECK_OK(datamunge_algorithms_girvan_newman_run(g.vertex_count, g.edges, g.edge_count, 2, &r));
  CHECK(r.group_count == 2 && r.offsets[1] == 3 && r.offsets[2] == 6 && r.work.rounds == 1 && r.work.removed_edges == 1);
  CHECK(r.members[0] == 0 && r.members[3] == 3);
  const size_t* rows[2] = {r.members, r.members + 3};
  const size_t sizes[2] = {3, 3};
  double q = 0;
  CHECK_OK(datamunge_algorithms_graph_modularity(g.vertex_count, g.edges, g.edge_count, rows, sizes, 2, &q));
  CHECK(fabs(q - (6.0 / 7 - 2 * (7.0 / 14) * (7.0 / 14))) < 1e-15);
  CHECK_STATUS(datamunge_algorithms_graph_modularity(g.vertex_count, g.edges, g.edge_count, rows, sizes, 1, &q),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "graph modularity: incomplete partition");
  datamunge_algorithms_GirvanNewmanRun_free(&r);

  datamunge_algorithms_GirvanNewmanTrace t;
  CHECK_OK(datamunge_algorithms_girvan_newman_trace(g.vertex_count, g.edges, g.edge_count, 2, 0, &t));
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_CANONICAL && t.events[0].count == 7);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_STOP && t.events[t.event_count - 1].count == 2);
  CHECK(t.events[1].distance == -1);
  datamunge_algorithms_GirvanNewmanTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_girvan_newman_trace(g.vertex_count, g.edges, g.edge_count, 2, 20, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "girvan_newman: complete event quota/capacity");
  CHECK_STATUS(datamunge_algorithms_girvan_newman_run(g.vertex_count, g.edges, g.edge_count, 7, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_girvan_newman_run(2, g.edges, g.edge_count, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network analysis: endpoint out of range");

  datamunge_algorithms_EdgeBetweennessTrace bt;
  CHECK_OK(datamunge_algorithms_edge_betweenness_trace(g.vertex_count, g.edges, g.edge_count, 0, &bt));
  CHECK(bt.event_count > 0 && bt.events[bt.event_count - 1].kind == DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_EDGE_SCORE);
  datamunge_algorithms_EdgeBetweennessTrace_free(&bt);
  datamunge_algorithms_NetworkGraph_free(&g);

  CHECK_OK(datamunge_algorithms_layered_graph(3, 2, 0, &g));
  CHECK(g.vertex_count == 6 && g.edge_count == 8);
  datamunge_algorithms_NetworkGraph_free(&g);
  CHECK_STATUS(datamunge_algorithms_layered_graph(3, 2, 5, &g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_clique_bridge_graph(2, 2, 3, 0, &g), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
