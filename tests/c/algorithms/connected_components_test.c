/* C tests for datamunge/algorithms/connected_components.h. */
#include "../check.h"

#include <datamunge/algorithms/connected_components.h>
#include <datamunge/base/alloc.h>

int main(void) {
  /* Two diagonal cells: separate under 4-connectivity, joined under 8. */
  const int r0[3] = {1, 0, 0}, r1[3] = {0, 1, 0}, r2[3] = {0, 0, 1};
  const int* rows[3] = {r0, r1, r2};
  const size_t sizes[3] = {3, 3, 3};
  datamunge_algorithms_ConnectedComponents c;
  CHECK_OK(datamunge_algorithms_connected_components(rows, sizes, 3, false, &c));
  CHECK(c.count == 3 && c.rows == 3 && c.cols == 3 && c.labels[0] == 1 && c.labels[4] == 2 && c.labels[8] == 3);
  datamunge_algorithms_ConnectedComponents_free(&c);
  CHECK_OK(datamunge_algorithms_connected_components(rows, sizes, 3, true, &c));
  CHECK(c.count == 1 && c.labels[8] == 1 && c.labels[1] == 0);
  datamunge_algorithms_ConnectedComponents_free(&c);

  /* A U shape needs a union in the first pass. */
  const int u0[3] = {1, 0, 1}, u1[3] = {1, 1, 1};
  const int* urows[2] = {u0, u1};
  const datamunge_algorithms_ComponentLabelOptions none = {0, 0};
  datamunge_algorithms_ComponentLabelTrace t;
  CHECK_OK(datamunge_algorithms_connected_components_trace(urows, sizes, 2, false, none, &t));
  CHECK(t.analysis.result.count == 1 && t.analysis.work.labels_created == 2 && t.analysis.work.successful_unions == 1);
  CHECK(t.cell_count == 5 && t.provisional[2] == 2 && t.parent_count == 3 && t.root_to_dense[1] == 1);
  CHECK(t.union_count >= 2 && t.unions[t.union_count - 2].merged && !t.unions[t.union_count - 1].merged);
  datamunge_algorithms_ComponentLabelTrace_free(&t);
  const datamunge_algorithms_ComponentLabelOptions cap = {0, 3};
  CHECK_STATUS(datamunge_algorithms_connected_components_trace(urows, sizes, 2, false, cap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "components: actual event cap");
  CHECK(t.cells == NULL);
  datamunge_algorithms_ComponentLabelAnalysis a;
  const datamunge_algorithms_ComponentLabelOptions cells = {5, 0};
  CHECK_STATUS(datamunge_algorithms_connected_components_analyze(urows, sizes, 2, false, cells, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "components: complete cell cap");
  const size_t ragged[2] = {3, 2};
  CHECK_STATUS(datamunge_algorithms_connected_components(urows, ragged, 2, false, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "components: ragged image");

  /* Stats of the blobs example. */
  int blobs[144];
  datamunge_algorithms_component_blobs_example(blobs);
  const int* brows[12];
  size_t bsizes[12];
  for (int i = 0; i < 12; ++i) {
    brows[i] = blobs + 12 * i;
    bsizes[i] = 12;
  }
  CHECK_OK(datamunge_algorithms_connected_components(brows, bsizes, 12, false, &c));
  CHECK(c.count == 4);
  const int* lrows[12];
  for (int i = 0; i < 12; ++i) lrows[i] = c.labels + 12 * i;
  datamunge_algorithms_ConnectedComponentStats* s = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_connected_component_stats(lrows, bsizes, 12, c.count, &s, &n));
  CHECK(n == 4 && s[0].area == 9 && s[0].perimeter4 == 12 && s[0].centroid_row == 2 && s[0].min_col == 1);
  datamunge_free(s);
  CHECK_STATUS(datamunge_algorithms_connected_component_stats(lrows, bsizes, 12, 5, &s, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "components: missing dense ID");
  datamunge_algorithms_ConnectedComponents_free(&c);

  int* board = NULL;
  CHECK_OK(datamunge_algorithms_component_checkerboard(2, 3, 0, &board));
  CHECK(board[0] == 1 && board[1] == 0 && board[3] == 0 && board[4] == 1);
  datamunge_free(board);
  CHECK_STATUS(datamunge_algorithms_component_checkerboard(0, 3, 0, &board), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_component_checkerboard(4, 4, 15, &board), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "checkerboard: complete cell cap");
  return check_finish();
}
