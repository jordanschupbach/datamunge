/** @file minimum_degree_test.c
 *  @brief C tests for the minimum-degree elimination producer. */
#include <datamunge/algorithms/minimum_degree.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* star {0:{1,2}}: vertex 1 eliminated first, no fill afterwards */
  const int entries[] = {1, 2, 0, 0};
  const size_t offsets[] = {0, 2, 3, 4};
  int order[3];
  CHECK_OK(datamunge_algorithms_minimum_degree_ordering(entries, offsets, 3, order));
  CHECK(order[0] == 1 && order[1] == 0 && order[2] == 2);

  datamunge_algorithms_MinimumDegreeTrace t;
  CHECK_OK(datamunge_algorithms_minimum_degree_trace(entries, offsets, 3, 1000000, &t));
  CHECK(t.vertex_count == 3 && t.fill_edges == 0);
  CHECK(t.steps[0].vertex == 1 && t.steps[0].neighbor_count == 1 && t.neighbors[t.steps[0].neighbor_first] == 0);
  /* captured: 3 rows + 4 refs + 3 steps * 2 + neighbors (1 + 1 + 0) */
  CHECK(t.captured_entries == 3 + 4 + 6 + 2);
  datamunge_algorithms_MinimumDegreeTrace_free(&t);
  CHECK(t.order == NULL);

  /* natural order eliminates the center first: one fill edge (1,2) */
  const int natural[] = {0, 1, 2};
  CHECK_OK(datamunge_algorithms_elimination_trace(entries, offsets, 3, natural, 3, 0, &t));
  CHECK(t.fill_edges == 1 && t.pair_trials == 1);
  CHECK(t.fill[0] == 1 && t.fill[1] == 2 && t.steps[0].fill_count == 1);
  datamunge_algorithms_MinimumDegreeTrace_free(&t);

  /* errors */
  const int bad[] = {3};
  const size_t bad_off[] = {0, 1};
  CHECK_STATUS(datamunge_algorithms_minimum_degree_ordering(bad, bad_off, 1, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "elimination: invalid graph ID");
  const int dup[] = {0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_elimination_trace(entries, offsets, 3, dup, 3, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "elimination: invalid permutation");
  CHECK_STATUS(datamunge_algorithms_elimination_trace(entries, offsets, 3, dup, 2, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "elimination: incomplete permutation");
  CHECK_STATUS(datamunge_algorithms_minimum_degree_trace(entries, offsets, 3, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "elimination: capture quota exceeded");
  CHECK(t.order == NULL);

  /* arrow and natural order */
  size_t aoff[5];
  int aent[6];
  CHECK_OK(datamunge_algorithms_minimum_degree_arrow(4, aoff, aent));
  CHECK(aoff[1] == 3 && aoff[4] == 6 && aent[0] == 1 && aent[2] == 3 && aent[3] == 0);
  CHECK_STATUS(datamunge_algorithms_minimum_degree_arrow(-1, aoff, aent), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "minimum_degree_arrow: negative size");
  int nat[4];
  CHECK_OK(datamunge_algorithms_elimination_natural_order(4, nat));
  CHECK(nat[3] == 3);
  CHECK_STATUS(datamunge_algorithms_elimination_natural_order(-2, nat), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_minimum_degree_ordering(NULL, NULL, 0, NULL));
  return check_finish();
}
