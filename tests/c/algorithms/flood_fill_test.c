/** @file flood_fill_test.c
 *  @brief C tests for datamunge/algorithms/flood_fill.h. */
#include <datamunge/algorithms/flood_fill.h>

#include "../check.h"

int main(void) {
  int g[DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_ROWS * DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_COLS];
  datamunge_algorithms_flood_fill_example(g);
  CHECK(g[0] == 1 && g[2 * 8 + 2] == 0 && g[5 * 8 + 6] == 1);
  int* rows[6];
  size_t widths[6];
  for (int i = 0; i < 6; ++i) {
    rows[i] = g + i * 8;
    widths[i] = 8;
  }
  datamunge_algorithms_FloodFillWork w;
  CHECK_OK(datamunge_algorithms_flood_fill_work(rows, widths, 6, 0, 0, 2, false, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FLOOD_FILL_FILLED && w.filled == 8 && w.target == 1);
  CHECK(w.discovered == w.filled && w.accepted_neighbors == 7 && w.neighbor_slots == 32);
  CHECK(g[0] == 2 && g[2 * 8 + 1] == 2 && g[3 * 8 + 5] == 1);
  CHECK_OK(datamunge_algorithms_flood_fill_work(rows, widths, 6, 0, 0, 2, false, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FLOOD_FILL_SAME_VALUE && w.filled == 0);
  CHECK_OK(datamunge_algorithms_flood_fill_work(rows, widths, 6, 9, 0, 2, false, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FLOOD_FILL_SEED_OUTSIDE);
  CHECK_OK(datamunge_algorithms_flood_fill_work(NULL, NULL, 0, 0, 0, 2, false, &w));
  CHECK(w.stop == DATAMUNGE_ALGORITHMS_FLOOD_FILL_EMPTY_GRID && w.cells == 0);
  widths[3] = 7;
  CHECK_STATUS(datamunge_algorithms_flood_fill_work(rows, widths, 6, 0, 0, 3, false, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flood fill: ragged grid");
  CHECK(g[0] == 2);
  widths[3] = 8;

  /* 8-connectivity joins the diagonal 1s at (3,5)-(5,6) into one component of 5 cells. */
  datamunge_algorithms_FloodFillTrace t;
  CHECK_OK(datamunge_algorithms_flood_fill_trace((const int* const*)rows, widths, 6, 3, 5, 7, true, 0, &t));
  CHECK(t.work.filled == 5 && t.visit_count == 5 && t.probe_count == t.work.neighbor_slots);
  CHECK(t.input[3 * 8 + 5] == 1 && t.output[3 * 8 + 5] == 7 && g[3 * 8 + 5] == 1);
  CHECK(t.visits[0].row == 3 && t.visits[0].col == 5 && t.visits[0].probe_begin == 0);
  datamunge_algorithms_FloodFillTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_flood_fill_trace((const int* const*)rows, widths, 6, 3, 5, 7, true, 10, &t),
               DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_FloodFillNeighborhood n = datamunge_algorithms_flood_fill_neighborhood(3, 3, 0, 0, false);
  CHECK(n.count == 4 && !n.candidates[0].in_bounds && n.candidates[1].in_bounds && n.candidates[1].row == 1);
  n = datamunge_algorithms_flood_fill_neighborhood(3, 3, 3, 0, true);
  CHECK(n.count == 0);
  return check_finish();
}
