/* C tests for datamunge/algorithms/summed_area_table.h */
#include <datamunge/algorithms/summed_area_table.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  double g[36];
  double* prefix = NULL;
  datamunge_algorithms_SummedAreaStep* steps = NULL;
  size_t count = 0;
  datamunge_algorithms_summed_area_example_grid(g);
  CHECK(g[0] == 1 && g[35] == 36);
  datamunge_algorithms_SummedAreaOptions o = datamunge_algorithms_SummedAreaOptions_default();
  CHECK(!o.capture && o.max_cells == 1000000);
  o.capture = true;
  CHECK_OK(datamunge_algorithms_summed_area_build(g, 6, 6, &o, &prefix, &steps, &count));
  CHECK(count == 36 && prefix[0] == 0 && prefix[7 * 7 - 1] == 666); /* 1 + ... + 36 */
  CHECK(steps[7].row == 1 && steps[7].col == 1 && steps[7].value == 1 + 2 + 7 + 8);
  datamunge_algorithms_SummedAreaQuery q;
  CHECK_OK(datamunge_algorithms_summed_area_query(prefix, 6, 6, 1, 1, 2, 2, &q));
  CHECK(q.value == 8 + 9 + 14 + 15 && q.lookups == 4);
  double mean = 0;
  CHECK_OK(datamunge_algorithms_summed_area_rect_mean(prefix, 6, 6, 0, 0, 5, 5, &mean));
  CHECK(mean == 18.5);
  CHECK_STATUS(datamunge_algorithms_summed_area_query(prefix, 6, 6, 2, 0, 1, 0, &q), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "summed-area inclusive rectangle");
  CHECK_STATUS(datamunge_algorithms_summed_area_query(prefix, 6, 6, 0, 0, 6, 0, &q), DATAMUNGE_OUT_OF_RANGE);
  datamunge_free(prefix);
  datamunge_free(steps);

  o.max_records = 10;
  CHECK_STATUS(datamunge_algorithms_summed_area_build(g, 6, 6, &o, &prefix, &steps, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "summed-area history");
  o = datamunge_algorithms_SummedAreaOptions_default();
  o.max_cells = 48;
  CHECK_STATUS(datamunge_algorithms_summed_area_build(g, 6, 6, &o, &prefix, &steps, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "summed-area cells");
  g[3] = NAN;
  CHECK_STATUS(datamunge_algorithms_summed_area_build(g, 6, 6, NULL, &prefix, &steps, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "summed-area finite grid");
  g[3] = 1e308;
  g[4] = 1e308;
  CHECK_STATUS(datamunge_algorithms_summed_area_build(g, 6, 6, NULL, &prefix, &steps, &count), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "summed-area arithmetic");
  CHECK_OK(datamunge_algorithms_summed_area_build(NULL, 0, 3, NULL, &prefix, &steps, &count));
  CHECK(prefix[3] == 0 && steps == NULL && count == 0);
  datamunge_free(prefix);
  return check_finish();
}
