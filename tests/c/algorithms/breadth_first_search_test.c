/* C tests for datamunge/algorithms/breadth_first_search.h. */
#include <datamunge/algorithms/breadth_first_search.h>

#include "../check.h"

int main(void) {
  /* 0-1, 0-2, 1-3, 2-3, 3-4: two equal routes to 3; the first discovery (via 1) wins. */
  const size_t e[] = {0, 1, 0, 2, 1, 3, 2, 3, 3, 4};
  datamunge_algorithms_UnweightedSearchResult r;
  CHECK_OK(datamunge_algorithms_breadth_first_search(5, e, 5, 0, 4, true, &r));
  CHECK(r.found && r.path_size == 4 && r.path[0] == 0 && r.path[1] == 1 && r.path[2] == 3 && r.path[3] == 4);
  CHECK(r.order_size == 5 && r.order[0] == 0 && r.order[1] == 1 && r.order[2] == 2 && r.order[4] == 4);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  CHECK(r.path == NULL && r.order == NULL);
  CHECK_OK(datamunge_algorithms_breadth_first_search(5, e, 5, 4, 0, true, &r));
  CHECK(!r.found && r.path_size == 0 && r.order_size == 1);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_breadth_first_search(5, e, 5, 4, 0, false, &r));
  CHECK(r.found && r.path_size == 4 && r.path[1] == 3 && r.path[2] == 1);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_breadth_first_search(1, NULL, 0, 0, 0, true, &r));
  CHECK(r.found && r.path_size == 1 && r.order_size == 1);
  datamunge_algorithms_UnweightedSearchResult_free(&r);

  datamunge_algorithms_BreadthFirstTrace t;
  CHECK_OK(datamunge_algorithms_breadth_first_search_trace(5, e, 5, 0, 3, true, true, &t));
  CHECK(t.result.found && t.step_count == 4 && t.queues_recorded && t.goal_requested && t.directed);
  CHECK(t.steps[0].vertex == 0 && t.steps[0].discovered_size == 2 && t.steps[0].queue_size_before == 1);
  CHECK(t.discovered_values[t.steps[0].discovered_offset] == 1 && t.discovered_values[t.steps[0].discovered_offset + 1] == 2);
  CHECK(t.steps[1].queue_size_before == 2 && t.queue_values[t.steps[1].queue_offset] == 1 &&
        t.queue_values[t.steps[1].queue_offset + 1] == 2);
  CHECK(t.steps[3].reached_goal && t.steps[3].vertex == 3 && t.steps[3].edges_examined == 0);
  CHECK(t.distance[3] == 2 && t.distance[4] == 5 && t.predecessor[0] == 5 && t.predecessor[3] == 1);
  CHECK(t.layer_count == 3 && t.layer_counts[0] == 1 && t.layer_counts[1] == 2 && t.layer_counts[2] == 1);
  CHECK(t.edges_examined == 4 && t.adjacency_entries == 5 && t.vertices_enqueued == 4 && t.max_queue_size == 2);
  datamunge_algorithms_BreadthFirstTrace_free(&t);

  CHECK_OK(datamunge_algorithms_breadth_first_traversal(6, e, 5, 0, false, false, &t));
  CHECK(!t.result.found && t.result.path_size == 0 && t.result.order_size == 5 && !t.goal_requested);
  CHECK(!t.queues_recorded && t.queue_values_size == 0 && t.adjacency_entries == 10 && t.edges_examined == 10);
  CHECK(t.distance[5] == 6 && t.distance[4] == 3 && t.layer_count == 4);
  datamunge_algorithms_BreadthFirstTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_breadth_first_search(5, e, 5, 0, 5, true, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "breadth_first_search: terminal out of range");
  CHECK_STATUS(datamunge_algorithms_breadth_first_traversal(0, NULL, 0, 0, true, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "breadth_first_search: terminal out of range");
  const size_t bad[] = {0, 9};
  CHECK_STATUS(datamunge_algorithms_breadth_first_search_trace(5, bad, 1, 0, 0, true, true, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "breadth_first_search: endpoint out of range");
  return check_finish();
}
