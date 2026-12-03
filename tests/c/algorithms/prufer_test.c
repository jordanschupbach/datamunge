/** @file prufer_test.c
 *  @brief C tests for Prüfer coding (prufer.h). */
#include <datamunge/algorithms/prufer.h>

#include "../check.h"

int main(void) {
  /* Star centred at 0 on 4 vertices: code (0, 0); survivors 0 and 3. */
  const size_t star[] = {0, 1, 0, 2, 0, 3};
  datamunge_algorithms_PruferEncoding e;
  CHECK_OK(datamunge_algorithms_tree_to_prufer(4, star, 3, &e));
  CHECK(e.sequence_size == 2 && e.sequence[0] == 0 && e.sequence[1] == 0);
  CHECK(e.survivors[0] == 0 && e.survivors[1] == 3);
  datamunge_algorithms_PruferEncoding_free(&e);

  /* Path 0-1-2-3: code (1, 2). */
  const size_t path[] = {2, 3, 0, 1, 1, 2};
  CHECK_OK(datamunge_algorithms_tree_to_prufer_trace(4, path, 3, (datamunge_algorithms_PruferOptions){0, 0}, &e));
  CHECK(e.sequence[0] == 1 && e.sequence[1] == 2);
  CHECK(e.initial_size == 2 && e.initial_leaves[0] == 0 && e.initial_leaves[1] == 3);
  CHECK(e.step_count == 2 && e.steps[0].leaf == 0 && e.steps[0].neighbor_degree_before == 2);
  CHECK(e.steps[0].after_size == 2 && e.leaf_pool[e.steps[0].after_offset] == 1);
  datamunge_algorithms_PruferEncoding_free(&e);

  const size_t code[] = {1, 2};
  datamunge_algorithms_PruferDecoding d;
  CHECK_OK(datamunge_algorithms_prufer_to_tree_trace(code, 2, (datamunge_algorithms_PruferOptions){0, 0}, &d));
  CHECK(d.edge_count == 3 && d.edges[0] == 0 && d.edges[1] == 1 && d.edges[2] == 1 && d.edges[3] == 2);
  CHECK(d.edges[4] == 2 && d.edges[5] == 3);
  CHECK(d.step_count == 3 && d.steps[2].final_edge && d.steps[2].after_size == 0);
  datamunge_algorithms_PruferDecoding_free(&d);
  CHECK_OK(datamunge_algorithms_prufer_to_tree(NULL, 0, &d));
  CHECK(d.edge_count == 1 && d.edges[0] == 0 && d.edges[1] == 1);
  datamunge_algorithms_PruferDecoding_free(&d);

  datamunge_algorithms_PruferEnumeration en;
  CHECK_OK(datamunge_algorithms_prufer_enumeration(5, 1000000, &en));
  CHECK(en.cayley_count == 125 && en.sequences == 125 && en.distinct_trees == 125);
  CHECK_STATUS(datamunge_algorithms_prufer_enumeration(5, 124, &en), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cayley enumeration cap");

  const size_t cycle[] = {0, 1, 1, 2, 2, 0};
  CHECK_STATUS(datamunge_algorithms_tree_to_prufer(4, cycle, 3, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prufer graph not a tree");
  const size_t loop[] = {1, 1};
  CHECK_STATUS(datamunge_algorithms_tree_to_prufer(2, loop, 1, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prufer endpoint or self loop");
  CHECK_STATUS(datamunge_algorithms_tree_to_prufer(1, NULL, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prufer needs two vertices");
  const size_t bad[] = {4};
  CHECK_STATUS(datamunge_algorithms_prufer_to_tree(bad, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prufer code label");
  CHECK_STATUS(datamunge_algorithms_prufer_to_tree_trace(code, 2, (datamunge_algorithms_PruferOptions){3, 0}, &d),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prufer vertex cap");
  CHECK_STATUS(datamunge_algorithms_prufer_to_tree_trace(code, 2, (datamunge_algorithms_PruferOptions){0, 3}, &d),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prufer history cap");
  CHECK(d.edges == NULL);
  return check_finish();
}
