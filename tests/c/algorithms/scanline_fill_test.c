/** @file scanline_fill_test.c
 *  @brief C tests for datamunge/algorithms/scanline_fill.h. */
#include "../check.h"

#include <datamunge/algorithms/scanline_fill.h>
#include <limits.h>

int main(void) {
  const datamunge_algorithms_Point2D square[4] = {{0, 0}, {3, 0}, {3, 2}, {0, 2}};
  datamunge_algorithms_ScanlineRun r;
  CHECK_OK(datamunge_algorithms_scanline_fill_run(square, 4, NULL, 0, &r));
  CHECK(r.pixel_count == 6);
  CHECK(r.pixels[0].x == 0 && r.pixels[0].y == 0);
  CHECK(r.pixels[2].x == 2 && r.pixels[2].y == 0);
  CHECK(r.pixels[5].x == 2 && r.pixels[5].y == 1);
  CHECK(r.scanlines == 2 && r.edge_tests == 8 && r.intersections == 4);
  CHECK(r.row_count == 0 && r.rows == NULL);
  datamunge_algorithms_ScanlineRun_free(&r);
  CHECK(r.pixels == NULL);
  datamunge_algorithms_ScanlineRun_free(NULL);

  CHECK_OK(datamunge_algorithms_scanline_fill_run(square, 4, NULL, 1, &r));
  CHECK(r.row_count == 2);
  CHECK(r.rows[0].y == 0 && r.rows[0].center == 0.5L);
  CHECK(r.rows[0].crossing_count == 2 && r.rows[0].crossings[0] == 0.0L && r.rows[0].crossings[1] == 3.0L);
  CHECK(r.rows[0].paired_count == 1 && r.rows[0].paired[0].first == 0 && r.rows[0].paired[0].last == 2);
  CHECK(r.rows[1].merged_count == 1);
  datamunge_algorithms_ScanlineRun_free(&r);

  /* Clip to a single column and row. */
  datamunge_algorithms_ScanlineOptions o = datamunge_algorithms_ScanlineOptions_default();
  CHECK(o.max_pixels == 1000000 && o.min_x == INT_MIN);
  o.min_x = o.max_x = 1;
  o.min_y = o.max_y = 1;
  CHECK_OK(datamunge_algorithms_scanline_fill_run(square, 4, &o, 0, &r));
  CHECK(r.pixel_count == 1 && r.pixels[0].x == 1 && r.pixels[0].y == 1);
  datamunge_algorithms_ScanlineRun_free(&r);

  /* Degenerate inputs fill nothing. */
  CHECK_OK(datamunge_algorithms_scanline_fill_run(square, 2, NULL, 0, &r));
  CHECK(r.pixel_count == 0 && r.scanlines == 0);
  const datamunge_algorithms_Point2D flat[3] = {{0, 1}, {5, 1}, {2, 1}};
  CHECK_OK(datamunge_algorithms_scanline_fill_run(flat, 3, NULL, 0, &r));
  CHECK(r.pixel_count == 0);

  o = datamunge_algorithms_ScanlineOptions_default();
  o.min_x = 2;
  o.max_x = 1;
  CHECK_STATUS(datamunge_algorithms_scanline_fill_run(square, 4, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scanline: reversed clip");
  const datamunge_algorithms_Point2D bad[3] = {{0, 0}, {NAN, 1}, {1, 1}};
  CHECK_STATUS(datamunge_algorithms_scanline_fill_run(bad, 3, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scanline: finite vertices required");
  o = datamunge_algorithms_ScanlineOptions_default();
  o.max_pixels = 5;
  CHECK_STATUS(datamunge_algorithms_scanline_fill_run(square, 4, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "scanline: capacity/policy");
  CHECK(r.pixels == NULL && r.pixel_count == 0);
  o = datamunge_algorithms_ScanlineOptions_default();
  o.max_vertices = 3;
  CHECK_STATUS(datamunge_algorithms_scanline_fill_run(square, 4, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  o = datamunge_algorithms_ScanlineOptions_default();
  o.max_trace_entries = 4;
  CHECK_STATUS(datamunge_algorithms_scanline_fill_run(square, 4, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
