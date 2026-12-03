/* C tests for datamunge/algorithms/symbolic_cholesky.h */
#include <datamunge/algorithms/symbolic_cholesky.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* Star centred at 0: eliminating 0 fills every pair of 1, 2, 3. */
  const int r0[3] = {1, 2, 3}, r1[2] = {0, 0}, r2[1] = {2}, r3[1] = {0};
  const int* rows[4] = {r0, r1, r2, r3};
  const size_t sizes[4] = {3, 2, 1, 1};
  datamunge_algorithms_SymbolicCholeskyAdjacency adj = {rows, sizes, 4};
  datamunge_algorithms_SymbolicCholeskyRun r;
  CHECK_OK(datamunge_algorithms_symbolic_cholesky_trace(adj, NULL, &r));
  CHECK(r.input_edges == 3 && r.fill_count == 3 && r.pair_tests == 4 && r.factor_entries == 6);
  CHECK(r.fill[0].u == 1 && r.fill[0].v == 2 && r.fill[2].u == 2 && r.fill[2].v == 3);
  CHECK(r.lower_offsets[4] == 6 && r.lower_values[r.lower_offsets[3]] == 0 && r.lower_values[r.lower_offsets[3] + 2] == 2);
  CHECK(r.step_count == 4 && r.steps[0].higher_count == 3 && r.steps[0].fill_count == 3);
  CHECK(r.step_higher[r.steps[1].higher_begin] == 2 && r.steps[1].cumulative_pairs == 4);
  datamunge_algorithms_SymbolicCholeskyRun_free(&r);
  datamunge_algorithms_SymbolicCholeskyRun_free(NULL);

  CHECK_OK(datamunge_algorithms_symbolic_cholesky_run(adj, NULL, &r));
  CHECK(r.steps == NULL && r.fill_count == 3);
  datamunge_algorithms_SymbolicCholeskyRun_free(&r);

  datamunge_algorithms_SymbolicCholeskyOptions o = datamunge_algorithms_SymbolicCholeskyOptions_default();
  o.max_edges = 4;
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_run(adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "symbolic Cholesky edges");
  o = datamunge_algorithms_SymbolicCholeskyOptions_default();
  o.max_pair_tests = 2;
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_run(adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "symbolic Cholesky pair work");
  o = datamunge_algorithms_SymbolicCholeskyOptions_default();
  o.max_history_values = 5;
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_trace(adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "symbolic Cholesky history");
  o = datamunge_algorithms_SymbolicCholeskyOptions_default();
  o.max_vertices = 3;
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_run(adj, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "symbolic Cholesky vertices");
  adj.count = 3;
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_run(adj, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "symbolic Cholesky neighbor");
  adj.count = 0;
  CHECK_OK(datamunge_algorithms_symbolic_cholesky_run(adj, NULL, &r));
  CHECK(r.vertex_count == 0 && r.lower_offsets[0] == 0);
  datamunge_algorithms_SymbolicCholeskyRun_free(&r);

  size_t* off = NULL;
  int* val = NULL;
  CHECK_OK(datamunge_algorithms_symbolic_cholesky_grid(3, &off, &val));
  CHECK(off[9] == 24 && off[1] == 2 && val[0] == 1 && val[1] == 3);
  datamunge_free(off);
  datamunge_free(val);
  CHECK_STATUS(datamunge_algorithms_symbolic_cholesky_grid(1001, &off, &val), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "symbolic grid side");
  return check_finish();
}
