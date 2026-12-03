/* C tests for datamunge/algorithms/iterative_deepening.h. */
#include <datamunge/algorithms/iterative_deepening.h>

#include "../check.h"

int main(void) {
  /* 0->1->2->3 and a shortcut 0->3 listed last: depth 1 finds 0,3. */
  const size_t e[] = {0, 1, 1, 2, 2, 3, 0, 3};
  datamunge_algorithms_BasicPathResult r;
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs(4, e, 4, 0, 3, 10, &r));
  CHECK(r.found && r.path_size == 2 && r.path[0] == 0 && r.path[1] == 3 && r.expanded == 1 + 3);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs(4, e, 3, 0, 3, 10, &r));
  CHECK(r.found && r.path_size == 4);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs(4, e, 3, 0, 3, 2, &r));
  CHECK(!r.found && r.path_size == 0);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_iterative_deepening_dfs(4, e, 4, 0, 4, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "IDDFS terminal outside graph");

  datamunge_algorithms_DeepeningOptions o = {1000000, 1000000, 1000000};
  datamunge_algorithms_DeepeningRun run;
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs_run(4, e, 3, 0, 3, 99, o, &run));
  CHECK(run.effective_max_depth == 3 && run.pass_count == 4 && run.passes[3].found && !run.passes[2].found);
  CHECK(run.passes[0].entered == 1 && run.passes[0].cutoffs == 1 && run.passes[1].edges_examined == 1);
  datamunge_algorithms_DeepeningRun_free(&run);
  o.max_vertices = 3;
  CHECK_STATUS(datamunge_algorithms_iterative_deepening_dfs_run(4, e, 3, 0, 3, 99, o, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "IDDFS complete graph cap");
  o.max_vertices = 0;

  datamunge_algorithms_DeepeningTrace t;
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs_trace(4, e, 4, 0, 3, 5, o, &t));
  CHECK(t.n == 4 && t.edge_count == 4 && t.edges[7] == 3 && t.run.result.found);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_DEEPENING_PASS_START && t.events[1].kind == DATAMUNGE_ALGORITHMS_DEEPENING_ENTER);
  CHECK(t.events[2].kind == DATAMUNGE_ALGORITHMS_DEEPENING_CUTOFF && t.events[3].kind == DATAMUNGE_ALGORITHMS_DEEPENING_LEAVE);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_DEEPENING_PASS_END);
  CHECK(t.events[t.event_count - 2].kind == DATAMUNGE_ALGORITHMS_DEEPENING_GOAL && t.events[t.event_count - 2].edge_index == 3);
  datamunge_algorithms_DeepeningTrace_free(&t);
  o.max_events = 3;
  CHECK_STATUS(datamunge_algorithms_iterative_deepening_dfs_trace(4, e, 4, 0, 3, 5, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "IDDFS actual event cap");
  return check_finish();
}
