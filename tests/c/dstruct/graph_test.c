/** @file graph_test.c
 *  @brief The C integer-id graphs: traversal, topological order, components, shortest paths, MST. */
#include <datamunge/dstruct/graph.h>

#include "../check.h"

static void directed(void) {
  datamunge_dstruct_DirectedGraph* g = NULL;
  CHECK_OK(datamunge_dstruct_DirectedGraph_create(&g));
  size_t id = 0;
  for (int i = 0; i < 4; ++i) CHECK_OK(datamunge_dstruct_DirectedGraph_add_vertex(g, &id));
  int added = 0;
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 0, 1, &added));
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 0, 2, &added));
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 1, 3, &added));
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 2, 3, &added));
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 2, 3, &added));
  CHECK(!added);
  CHECK(datamunge_dstruct_DirectedGraph_edge_count(g) == 4);
  size_t order[4], count = 0;
  CHECK_OK(datamunge_dstruct_DirectedGraph_bfs(g, 0, order, &count));
  CHECK(count == 4 && order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3);
  CHECK_OK(datamunge_dstruct_DirectedGraph_topological_sort(g, order));
  CHECK(order[0] == 0 && order[3] == 3);
  CHECK_STATUS(datamunge_dstruct_DirectedGraph_bfs(g, 9, order, &count), DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_dstruct_DirectedGraph_add_edge(g, 3, 0, &added));
  CHECK_STATUS(datamunge_dstruct_DirectedGraph_topological_sort(g, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_dstruct_DirectedGraph_remove_vertex(g, 0)); /* ids 1..3 become 0..2 */
  CHECK(datamunge_dstruct_DirectedGraph_vertex_count(g) == 3);
  CHECK(datamunge_dstruct_DirectedGraph_edge_count(g) == 2);
  CHECK(datamunge_dstruct_DirectedGraph_has_edge(g, 0, 2));
  datamunge_dstruct_DirectedGraph_free(g);
}

static void undirected(void) {
  datamunge_dstruct_UndirectedGraph* g = NULL;
  CHECK_OK(datamunge_dstruct_UndirectedGraph_create(&g));
  size_t id = 0;
  for (int i = 0; i < 5; ++i) CHECK_OK(datamunge_dstruct_UndirectedGraph_add_vertex(g, &id));
  int added = 0, cycle = 1;
  CHECK_OK(datamunge_dstruct_UndirectedGraph_add_edge(g, 0, 1, &added));
  CHECK_OK(datamunge_dstruct_UndirectedGraph_add_edge(g, 1, 2, &added));
  CHECK_OK(datamunge_dstruct_UndirectedGraph_add_edge(g, 3, 4, &added));
  CHECK_OK(datamunge_dstruct_UndirectedGraph_has_cycle(g, &cycle));
  CHECK(!cycle);
  size_t order[5], offsets[6], count = 0;
  CHECK_OK(datamunge_dstruct_UndirectedGraph_connected_components(g, order, offsets, &count));
  CHECK(count == 2 && offsets[1] == 3 && offsets[2] == 5);
  CHECK_OK(datamunge_dstruct_UndirectedGraph_add_edge(g, 2, 0, &added));
  CHECK_OK(datamunge_dstruct_UndirectedGraph_has_cycle(g, &cycle));
  CHECK(cycle);
  datamunge_dstruct_UndirectedGraph_free(g);
}

static void weighted(void) {
  datamunge_dstruct_WeightedGraph_f64* g = NULL;
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_create(0, &g));
  size_t id = 0;
  for (int i = 0; i < 4; ++i) CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_vertex(g, &id));
  int is_new = 0;
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 0, 1, 1.0, &is_new));
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 1, 2, 2.0, &is_new));
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 0, 2, 5.0, &is_new));
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 2, 3, 1.0, &is_new));
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 2, 0, 4.0, &is_new)); /* replaces 0-2 */
  CHECK(!is_new);
  double dist[4], w = 0.0;
  size_t pred[4];
  unsigned char reached[4];
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_edge_weight(g, 0, 2, &w));
  CHECK(w == 4.0);
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_dijkstra(g, 0, NULL, NULL, dist, pred, reached));
  CHECK(reached[3] && dist[3] == 4.0 && pred[3] == 2 && pred[2] == 1);
  int negative = 1;
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_bellman_ford(g, 0, dist, pred, reached, &negative));
  CHECK(!negative && dist[2] == 3.0);
  datamunge_dstruct_WeightedGraph_f64* tree = NULL;
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_minimum_spanning_tree(g, &tree));
  CHECK(datamunge_dstruct_WeightedGraph_f64_edge_count(tree) == 3);
  CHECK(!datamunge_dstruct_WeightedGraph_f64_has_edge(tree, 0, 2));
  datamunge_dstruct_WeightedGraph_f64_free(tree);
  CHECK_STATUS(datamunge_dstruct_WeightedGraph_f64_strongly_connected_components(g, NULL, NULL, NULL),
               DATAMUNGE_LOGIC_ERROR);
  CHECK_OK(datamunge_dstruct_WeightedGraph_f64_add_edge(g, 1, 3, -1.0, &is_new));
  CHECK_STATUS(datamunge_dstruct_WeightedGraph_f64_dijkstra(g, 0, NULL, NULL, dist, pred, reached),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_dstruct_WeightedGraph_f64_free(g);
}

int main(void) {
  directed();
  undirected();
  weighted();
  return check_finish();
}
