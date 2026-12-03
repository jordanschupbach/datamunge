/* C tests for datamunge/algorithms/subgraph_isomorphism.h */
#include <datamunge/algorithms/subgraph_isomorphism.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_algorithms_SubgraphAdjacency cycle_view(const int* ids, size_t n, const int** rows, size_t* sizes) {
  size_t i;
  datamunge_algorithms_SubgraphAdjacency a;
  for (i = 0; i < n; ++i) {
    rows[i] = ids + 2 * i;
    sizes[i] = 2;
  }
  a.rows = rows;
  a.sizes = sizes;
  a.count = n;
  return a;
}

int main(void) {
  int *c3 = NULL, *c4 = NULL;
  const int *r3[3], *r4[4];
  size_t s3[3], s4[4];
  CHECK_OK(datamunge_algorithms_subgraph_cycle_graph(3, &c3));
  CHECK_OK(datamunge_algorithms_subgraph_cycle_graph(4, &c4));
  CHECK(c4[0] == 3 && c4[1] == 1 && c4[6] == 2 && c4[7] == 0);
  datamunge_algorithms_SubgraphAdjacency t3 = cycle_view(c3, 3, r3, s3), q4 = cycle_view(c4, 4, r4, s4);

  /* A triangle is not a subgraph of the 4-cycle; a 3-path is. */
  datamunge_algorithms_SubgraphRun r;
  CHECK_OK(datamunge_algorithms_subgraph_isomorphism_run(3, t3, 4, q4, NULL, &r));
  CHECK(!r.found && r.mapping_size == 0 && r.target_count == 4 && !r.target_matched[0]);
  CHECK(r.pattern_degrees[0] == 2 && r.target_degrees[3] == 2 && r.backtracks > 0);
  datamunge_algorithms_SubgraphRun_free(&r);

  const int p0[1] = {1}, p1[2] = {0, 2}, p2[1] = {1};
  const int* prow[3] = {p0, p1, p2};
  size_t psz[3] = {1, 2, 1};
  datamunge_algorithms_SubgraphAdjacency path = {prow, psz, 3};
  CHECK_OK(datamunge_algorithms_subgraph_isomorphism_trace(3, path, 4, q4, NULL, &r));
  CHECK(r.found && r.mapping_size == 3 && r.mapping[0] == 0 && r.mapping[1] == 1 && r.mapping[2] == 2);
  CHECK(r.target_matched[0] && r.target_matched[2] && !r.target_matched[3]);
  CHECK(r.pattern_order == 3 && r.pattern_matrix[1] == 1 && r.pattern_matrix[2] == 0);
  CHECK(r.step_count > 0);
  CHECK_STR(r.steps[r.step_count - 1].action, "success");
  CHECK(r.steps[r.step_count - 1].target == -1 && r.steps[r.step_count - 1].mapping[2] == 2);
  CHECK_STR(r.steps[0].action, "assign");
  datamunge_algorithms_SubgraphRun_free(&r);
  datamunge_algorithms_SubgraphRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_subgraph_isomorphism_run(2, path, 4, q4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "subgraph: complete rows");
  datamunge_algorithms_SubgraphOptions o = datamunge_algorithms_SubgraphOptions_default();
  CHECK(o.max_pattern_vertices == 512);
  o.max_candidate_trials = 2;
  CHECK_STATUS(datamunge_algorithms_subgraph_isomorphism_run(3, t3, 4, q4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "subgraph: candidate policy");
  o = datamunge_algorithms_SubgraphOptions_default();
  o.max_matrix_cells = 20;
  CHECK_STATUS(datamunge_algorithms_subgraph_isomorphism_run(3, t3, 4, q4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "subgraph: matrix policy");

  /* Pattern larger than the target: no search, no degrees. */
  CHECK_OK(datamunge_algorithms_subgraph_isomorphism_run(4, q4, 3, t3, NULL, &r));
  CHECK(!r.found && r.pattern_degree_count == 0 && r.candidate_trials == 0);
  datamunge_algorithms_SubgraphRun_free(&r);

  int* bad = NULL;
  CHECK_STATUS(datamunge_algorithms_subgraph_cycle_graph(2, &bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "subgraph: cycle order");
  datamunge_free(c3);
  datamunge_free(c4);
  return check_finish();
}
