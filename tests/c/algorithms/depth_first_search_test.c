/* C tests for datamunge/algorithms/depth_first_search.h. */
#include <datamunge/algorithms/depth_first_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>

#include "../check.h"

int main(void) {
  /* 0->1, 1->2, 0->2, 2->0: DFS enters 0, 1, 2 (via 1), so the path is 0,1,2. */
  const size_t e[] = {0, 1, 1, 2, 0, 2, 2, 0};
  datamunge_algorithms_BasicPathResult r;
  CHECK_OK(datamunge_algorithms_depth_first_search(3, e, 4, 0, 2, &r));
  CHECK(r.found && r.path_size == 3 && r.path[0] == 0 && r.path[1] == 1 && r.path[2] == 2 && r.expanded == 3);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_OK(datamunge_algorithms_depth_first_search(4, e, 4, 0, 3, &r));
  CHECK(!r.found && r.path_size == 0 && r.expanded == 3);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_depth_first_search(3, e, 4, 0, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFS terminal outside graph");
  const size_t bad[] = {0, 9};
  CHECK_STATUS(datamunge_algorithms_depth_first_search(3, bad, 1, 0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFS endpoint outside graph");

  datamunge_algorithms_DepthFirstOptions o = {1000000, 1000000, 3000000};
  datamunge_algorithms_DepthFirstTrace t;
  CHECK_OK(datamunge_algorithms_depth_first_traversal(4, e, 4, 0, o, &t));
  CHECK(!t.goal_requested && t.goal == 4 && !t.result.found && t.edge_count == 4);
  CHECK(t.preorder_size == 3 && t.preorder[2] == 2 && t.postorder_size == 3 && t.postorder[0] == 2);
  CHECK(t.parent[0] == 4 && t.parent[2] == 1 && t.parent_edge[2] == 1 && t.parent_edge[0] == 4);
  CHECK(t.depth[3] == 4 && t.discovered_at[3] == 8 && t.finished_at[0] == 5 && t.discovered_at[2] == 2);
  CHECK(t.state[3] == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN && t.state[0] == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISHED);
  CHECK(t.work.edges_examined == 4 && t.work.active_edges == 1 && t.work.finished_edges == 1 && t.work.max_stack_size == 3);
  CHECK(t.event_count == 3 + 4 + 3 && t.events[0].kind == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_DISCOVER);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISH && t.events[t.event_count - 1].stack_size == 0);
  datamunge_algorithms_DepthFirstTrace_free(&t);
  CHECK(t.events == NULL && t.n == 0);
  CHECK_OK(datamunge_algorithms_depth_first_search_trace(3, e, 4, 0, 2, o, &t));
  CHECK(t.result.found && t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_GOAL);
  CHECK(t.state[2] == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_ACTIVE && t.finished_at[2] == 6);
  datamunge_algorithms_DepthFirstTrace_free(&t);
  o.max_events = 2;
  CHECK_STATUS(datamunge_algorithms_depth_first_search_trace(3, e, 4, 0, 2, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DFS actual event cap exceeded");
  o.max_vertices = 2;
  CHECK_STATUS(datamunge_algorithms_depth_first_search_trace(3, e, 4, 0, 2, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DFS complete graph cap exceeded");

  size_t* arcs = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_rooted_tree_edges(5, 2, 0, &arcs, &count));
  CHECK(count == 4 && arcs[0] == 0 && arcs[1] == 1 && arcs[4] == 1 && arcs[5] == 3 && arcs[6] == 1 && arcs[7] == 4);
  datamunge_free(arcs);
  CHECK_STATUS(datamunge_algorithms_rooted_tree_edges(5, 0, 0, &arcs, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rooted tree branching must be positive");
  CHECK_STATUS(datamunge_algorithms_rooted_tree_edges(5, 2, 3, &arcs, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rooted tree complete edge cap exceeded");
  return check_finish();
}
