/** @file class_regions_test.c
 *  @brief Colour tints and class-region shading: merged runs, quarter-cell overlaps, empty
 *         classes, axis limits, and a failing classifier. */
#include <datamunge/plot/class_regions.h>

#include "../check.h"

static datamunge_status halves(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  size_t* calls = (size_t*)user;
  for (size_t i = 0; i < n; ++i) {
    ++*calls;
    out[i] = x[i] + y > 1.0 ? 1u : 0u;
  }
  *done = n;
  return DATAMUNGE_OK;
}

/* Fails on its fourth point. */
static datamunge_status failing(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  size_t* calls = (size_t*)user;
  (void)x;
  (void)y;
  *done = 0;
  for (size_t i = 0; i < n; ++i) {
    if (++*calls > 3) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "classifier failed");
    out[i] = i == 0 ? 0u : 1u;
    *done = i + 1;
  }
  return DATAMUNGE_OK;
}

static datamunge_status only_two(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  (void)user;
  (void)y;
  for (size_t i = 0; i < n; ++i) out[i] = x[i] < 0.5 ? 2u : 0u;
  *done = n;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_plot_RGB blue = {37, 99, 235, 0.5};
  const datamunge_plot_RGB t = datamunge_plot_tint(blue, 0.8);
  CHECK(t.r == 211 && t.g == 224 && t.b == 251 && t.alpha == 1.0);
  const datamunge_plot_RGB same = datamunge_plot_tint(blue, 0.0);
  CHECK(same.r == 37 && same.g == 99 && same.b == 235);
  const datamunge_plot_RGB white = datamunge_plot_tint(blue, 1.0);
  CHECK(white.r == 255 && white.g == 255 && white.b == 255);

  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(p);
  const datamunge_plot_RGB fills[2] = {{219, 234, 254, 1.0}, {254, 226, 226, 1.0}};
  size_t calls = 0;
  CHECK_OK(datamunge_plot_add_class_regions(&b, halves, &calls, 0, 1, 0, 1, 2, fills, 2));
  CHECK(calls == 4);
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 3);
  /* Row 0 is one run of class 0 up to the box edge; its top overlaps row 1 by a quarter cell. */
  CHECK(v.series[0].x[0] == 0 && v.series[0].x[1] == 1 && v.series[0].y[0] == 0 && v.series[0].y[2] == 0.625);
  CHECK(v.series[1].x[1] == 0.625 && v.series[1].y[0] == 0.5 && v.series[1].y[2] == 1);
  CHECK(v.series[2].color.r == 254 && v.series[2].x[0] == 0.5 && v.series[2].filled);
  CHECK(v.settings->has_x_limits && v.settings->x_max == 1 && v.settings->y_min == 0);

  CHECK_STATUS(datamunge_plot_add_class_regions(&b, halves, &calls, 1, 0, 0, 1, 2, fills, 2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_class_regions: box must be increasing");

  /* Class 2 has no fill: its cells stay empty. Resolution 1 means 2. */
  CHECK_OK(datamunge_plot_add_class_regions(&b, only_two, NULL, 0, 1, 0, 1, 1, fills, 2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 5 && v.series[3].x[0] == 0.5);

  /* A failing classifier stops the shading; finished runs stay. Row 0 is (0, 1): two runs, both
     closed by the end of the row. Row 1 fails on its second point after classifying (0): that
     run is still open, so it is not drawn. */
  calls = 0;
  CHECK_STATUS(datamunge_plot_add_class_regions(&b, failing, &calls, 0, 1, 0, 1, 2, fills, 2),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "classifier failed");
  CHECK(calls == 4);
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 7 && v.series[5].x[1] == 0.625 && v.series[6].x[0] == 0.5);
  datamunge_plot_RPlot_free(p);
  return check_finish();
}
