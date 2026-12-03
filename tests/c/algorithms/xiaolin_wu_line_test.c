/** @file xiaolin_wu_line_test.c
 *  @brief C tests for algorithms/xiaolin_wu_line.h. */
#include "../check.h"

#include <datamunge/algorithms/xiaolin_wu_line.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <math.h>

int main(void) {
  datamunge_algorithms_WuPixel* p = NULL;
  size_t n = 0;
  /* Horizontal line at y = 0.25: two rows per column with weights 0.75 / 0.25. */
  CHECK_OK(datamunge_algorithms_xiaolin_wu_line(0, 0.25, 3, 0.25, DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS, &p, &n));
  CHECK(n == 8 && p[0].x == 0 && p[0].y == 0 && p[0].brightness == 0.75 && p[1].y == 1 && p[1].brightness == 0.25);
  datamunge_free(p);
  /* Clipped endpoints: the end columns get half ink. */
  CHECK_OK(datamunge_algorithms_xiaolin_wu_line(0, 0, 2, 0, DATAMUNGE_ALGORITHMS_WU_CLIPPED_COLUMNS, &p, &n));
  CHECK(n == 6 && p[0].brightness == 0.5 && p[2].brightness == 1 && p[4].brightness == 0.5);
  datamunge_free(p);
  /* Steep lines swap the roles of x and y. */
  CHECK_OK(datamunge_algorithms_xiaolin_wu_line(0, 0, 0, 2, DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS, &p, &n));
  CHECK(n == 6 && p[2].x == 0 && p[2].y == 1 && p[2].brightness == 1);
  datamunge_free(p);
  CHECK_STATUS(datamunge_algorithms_xiaolin_wu_line(NAN, 0, 1, 1, 0, &p, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wu: coordinate is non-finite or outside the safe int range");
  CHECK_STATUS(datamunge_algorithms_xiaolin_wu_line(0, 0, 1, 1, 7, &p, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wu: unknown endpoint policy");

  double xs[3] = {0, 5, 10}, ys[3] = {1, 1, 1};
  CHECK_OK(datamunge_algorithms_wu_scale_coordinates(xs, 3, 13));
  CHECK(xs[0] == 1 && xs[1] == 6 && xs[2] == 11);
  CHECK_OK(datamunge_algorithms_wu_scale_coordinates(ys, 3, 13));
  CHECK(ys[0] == 6);
  ys[1] = INFINITY;
  CHECK_STATUS(datamunge_algorithms_wu_scale_coordinates(ys, 3, 13), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wu: coordinates must be finite numeric cells");
  CHECK_STATUS(datamunge_algorithms_wu_check_viewport(0, 3, 10), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wu: viewport dimensions must be at least four");

  const double rx[2] = {0, 1}, ry[2] = {0, 0};
  CHECK_OK(datamunge_algorithms_wu_polyline(rx, ry, 2, 13, 13, DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS, &p, &n));
  CHECK(n == 22 && p[0].x == 1 && p[0].y == 6 && p[0].brightness == 1);

  datamunge_algorithms_WuPixelTable t;
  CHECK_OK(datamunge_algorithms_wu_pixel_table(p, n, &t));
  CHECK(t.rows == 22); /* (x, 6) with ink 1 and (x, 7) with ink 0 for x = 1..11 */
  datamunge_algorithms_WuPixelTable_free(&t);
  {
    datamunge_algorithms_WuPixel dup[3] = {{2, 1, 0.25}, {1, 5, 0.5}, {2, 1, 0.5}};
    CHECK_OK(datamunge_algorithms_wu_pixel_table(dup, 3, &t));
    CHECK(t.rows == 2 && t.x[0] == 1 && t.y[0] == 5 && t.x[1] == 2 && t.weight[1] == 0.75);
    datamunge_algorithms_WuPixelTable_free(&t);
    dup[1].brightness = 2;
    CHECK_STATUS(datamunge_algorithms_wu_pixel_table(dup, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Wu: contribution brightness must be finite and in [0,1]");
  }
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_wu_pixel_plot(&b, p, n));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 22 && !v.settings->show_grid && v.settings->x_min == 0.5 && v.settings->x_max == 11.5);
    CHECK(v.series[0].color.r == 0);
    CHECK_STATUS(datamunge_algorithms_wu_pixel_plot(&b, p, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Wu: cannot plot an empty pixel set");
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_free(p);
  return check_finish();
}
