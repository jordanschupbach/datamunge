/* C tests for datamunge/algorithms/graph_coloring.h */
#include "../check.h"
#include <datamunge/algorithms/graph_coloring.h>

int main(void) {
  /* 5-cycle plus a self-loop on 0: chromatic number 3 */
  const size_t edges[] = {0, 1, 1, 2, 2, 3, 3, 4, 4, 0, 0, 0};
  const size_t bad[] = {0, 7};
  datamunge_algorithms_ColoringOptions none = {0, 0, 0};
  datamunge_algorithms_ColoringOptions few = {0, 0, 5};
  datamunge_algorithms_ColoringAnalysis a;
  datamunge_algorithms_ColoringTrace t;
  size_t i, wrong[5];
  CHECK_OK(datamunge_algorithms_greedy_coloring_analyze(5, edges, 6, none, &a));
  CHECK(a.n == 5 && a.num_colors == 3);
  CHECK(datamunge_algorithms_is_proper_coloring(5, edges, 6, a.color, 5));
  for (i = 0; i < 5; ++i) CHECK(a.degree[i] == 2 && a.order[i] == i);
  CHECK(a.work.ignored_loops == 1 && a.work.adjacency_entries == 10 && a.work.max_degree == 2);
  CHECK(a.work.assignments == 5 && a.work.neighbor_visits == 10 && a.work.marker_slots == 15);
  CHECK(a.color[0] == 0 && a.color[1] == 1 && a.color[2] == 0 && a.color[3] == 1 && a.color[4] == 2);
  for (i = 0; i < 5; ++i) wrong[i] = a.color[i];
  datamunge_algorithms_ColoringAnalysis_free(&a);
  wrong[4] = 0;
  CHECK(!datamunge_algorithms_is_proper_coloring(5, edges, 6, wrong, 5));
  CHECK(!datamunge_algorithms_is_proper_coloring(5, edges, 6, wrong, 4));
  CHECK(!datamunge_algorithms_is_proper_coloring(5, bad, 1, wrong, 5));

  CHECK_OK(datamunge_algorithms_greedy_coloring_trace(5, edges, 6, none, &t));
  CHECK(t.event_count == 10 + t.analysis.work.color_probes + 5);
  CHECK(t.events[0].action == DATAMUNGE_ALGORITHMS_COLORING_NEIGHBOR && t.events[0].vertex == 0 && !t.events[0].colored);
  CHECK(t.events[t.event_count - 1].action == DATAMUNGE_ALGORITHMS_COLORING_ASSIGN && t.events[t.event_count - 1].color == 2);
  datamunge_algorithms_ColoringTrace_free(&t);

  CHECK_OK(datamunge_algorithms_greedy_coloring_analyze(0, edges, 0, none, &a));
  CHECK(a.n == 0 && a.num_colors == 0);
  datamunge_algorithms_ColoringAnalysis_free(&a);

  CHECK_STATUS(datamunge_algorithms_greedy_coloring_trace(5, edges, 6, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "coloring event quota");
  CHECK_STATUS(datamunge_algorithms_greedy_coloring_analyze(5, bad, 1, none, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "greedy_coloring: edge endpoint out of range (must be < n)");
  few.max_edges = 5;
  CHECK_STATUS(datamunge_algorithms_greedy_coloring_analyze(5, edges, 6, few, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "coloring complete input limit");
  return check_finish();
}
