/* C tests for datamunge/algorithms/backtracking.h. */
#include <datamunge/algorithms/backtracking.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  size_t* e = NULL;
  size_t m = 0;
  CHECK_OK(datamunge_algorithms_grid_graph_edges(2, 3, &e, &m));
  CHECK(m == 7); /* rows*(cols-1) + (rows-1)*cols */
  CHECK(e[0] == 0 && e[1] == 1);
  /* Simple paths corner to corner in a 2x3 grid: 4. */
  datamunge_algorithms_SimplePathCount c;
  CHECK_OK(datamunge_algorithms_count_simple_paths(6, e, m, 0, 5, false, 0, &c));
  CHECK(c.paths == 4);
  CHECK(c.max_depth == 5);
  datamunge_algorithms_HamiltonianSearch h;
  CHECK_OK(datamunge_algorithms_hamiltonian_path(6, e, m, 0, DATAMUNGE_ALGORITHMS_BRANCH_ORDER_INDEX, true, 0, &h));
  CHECK(h.found && h.path_size == 6 && h.path[0] == 0);
  datamunge_algorithms_HamiltonianSearch_free(&h);
  datamunge_free(e);

  CHECK_OK(datamunge_algorithms_complete_graph_edges(4, &e, &m));
  CHECK(m == 6);
  /* K4: simple paths between two vertices = 1 + 2 + 2 = 5. */
  CHECK_OK(datamunge_algorithms_count_simple_paths(4, e, m, 0, 3, false, 0, &c));
  CHECK(c.paths == 5);
  CHECK_OK(datamunge_algorithms_count_simple_paths(4, e, m, 0, 3, false, 3, &c));
  CHECK(c.nodes == 3);
  datamunge_free(e);

  /* Knight's tour on 5x5 from a corner exists (Warnsdorff finds it quickly). */
  CHECK_OK(datamunge_algorithms_knight_graph_edges(5, 5, &e, &m));
  CHECK_OK(datamunge_algorithms_hamiltonian_path(25, e, m, 0, DATAMUNGE_ALGORITHMS_BRANCH_ORDER_FEWEST_ONWARD, false,
                                                 0, &h));
  CHECK(h.found && h.path_size == 25 && !h.hit_limit);
  datamunge_algorithms_HamiltonianSearch_free(&h);
  CHECK_OK(datamunge_algorithms_hamiltonian_path(25, e, m, 0, DATAMUNGE_ALGORITHMS_BRANCH_ORDER_INDEX, false, 10, &h));
  CHECK(!h.found && h.hit_limit && h.path == NULL && h.nodes == 10);
  datamunge_algorithms_HamiltonianSearch_free(&h);
  datamunge_free(e);

  /* Errors. */
  const size_t bad[] = {0, 9};
  CHECK_STATUS(datamunge_algorithms_count_simple_paths(3, bad, 1, 0, 1, false, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backtracking: edge endpoint out of range");
  CHECK_STATUS(datamunge_algorithms_count_simple_paths(3, bad, 0, 0, 3, false, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "count_simple_paths: vertex out of range");
  CHECK_STATUS(datamunge_algorithms_hamiltonian_path(0, NULL, 0, 0, DATAMUNGE_ALGORITHMS_BRANCH_ORDER_INDEX, false, 0, &h),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamiltonian_path: start out of range");
  return check_finish();
}
