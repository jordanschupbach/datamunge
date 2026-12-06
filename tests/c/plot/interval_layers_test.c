/** @file interval_layers_test.c
 *  @brief Checks native interval layers through their plot builders.
 */
#include <datamunge/plot/interval_layers.h>

#include "../check.h"
#include <math.h>
#include <string.h>

/** @brief Provides a preallocated native scene for a facet. */
static datamunge_status panel_at(void* context, size_t index, datamunge_plot_PlotBuilder* out) {
  datamunge_plot_RPlot** scenes = context;
  *out = datamunge_plot_RPlot_builder(scenes[index]);
  return DATAMUNGE_OK;
}

/** @brief Fills a fixture's panels with a point, or a deliberate callback failure. */
static datamunge_status draw_panel(void* context, size_t index, datamunge_plot_PlotBuilder* plot) {
  (void)context;
  if (index == 1) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "test draw failed");
  const double x = 7, y = 3;
  return datamunge_plot_points(plot, &x, 1, &y, 1, (datamunge_text){0},
      (datamunge_plot_RGB){1, 2, 3, 1}, 2);
}

/** @brief Checks ordered polygons, labels and a strided centre line. */
static void check_fan(void) {
  const double xs[] = {0, -99, 2};
  const double center[] = {1, 1}, lo[] = {0, 0}, upper[] = {2, 2}, inner[] = {1.5, 1.5};
  const datamunge_cvec_f64 x = {xs, 2, 2};
  const datamunge_cvec_f64 y = datamunge_cvec_f64_of(center, 2);
  datamunge_plot_FanBand bands[] = {
    {.5, datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(inner, 2)},
    {.98765432, datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(upper, 2)}
  };
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_plot_add_fan(&plot, x, y, bands, 2, (datamunge_plot_RGB){37, 99, 235, 1}));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_series == 3 && view.n_legend == 2);
  if (view.n_series == 3) {
    CHECK_NEAR(view.series[0].y[0], 2, 0);
    CHECK_NEAR(view.series[1].color.alpha, .34, 1e-15);
    CHECK_NEAR(view.series[2].x[1], 2, 0);
  }
  if (view.n_legend == 2) {
    CHECK(view.legend_labels[0].size == 8 && memcmp(view.legend_labels[0].data, "98.7654%", 8) == 0);
    CHECK(view.legend_labels[1].size == 3 && memcmp(view.legend_labels[1].data, "50%", 3) == 0);
  }
  bands[1].upper = datamunge_cvec_f64_of(upper, 1);
  CHECK_STATUS(datamunge_plot_add_fan(&plot, x, y, bands, 2, (datamunge_plot_RGB){0}), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_series == 3);
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks stable intervals including numbered labels, per-row colours and inner bounds. */
static void check_intervals(void) {
  const double estimates[] = {3, 1, 1}, lowers[] = {2, 0, 0}, uppers[] = {4, 2, 2};
  const datamunge_cvec_f64 e = datamunge_cvec_f64_of(estimates, 3);
  const datamunge_cvec_f64 lo = datamunge_cvec_f64_of(lowers, 3), hi = datamunge_cvec_f64_of(uppers, 3);
  size_t order[3];
  CHECK_OK(datamunge_plot_interval_order(e, true, order));
  CHECK(order[0] == 1 && order[1] == 2 && order[2] == 0);
  double tied[34];
  size_t merged[34];
  for (size_t i = 0; i < 34; ++i) tied[i] = (double)(i % 2);
  tied[32] = tied[33] = NAN;
  CHECK_OK(datamunge_plot_interval_order(datamunge_cvec_f64_of(tied, 34), true, merged));
  for (size_t i = 0; i < 16; ++i) CHECK(merged[i] == 2 * i && merged[16 + i] == 2 * i + 1);
  CHECK(merged[32] == 32 && merged[33] == 33);
  const datamunge_plot_RGB colors[] = {{1, 0, 0, 1}, {2, 0, 0, 1}, {3, 0, 0, 1}};
  const datamunge_plot_IntervalPlotOptions options = {
      .inner_lower = e, .inner_upper = e, .sort = true, .reference = 0,
      .color = {37, 99, 235, 1}, .point_colors = colors, .point_color_count = 3};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_plot_interval_plot(&plot, e, lo, hi, &options));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_series == 3 && view.n_ablines == 1);
  CHECK(view.n_y_tick_labels == 3 && view.y_tick_labels[0].size == 1 && *view.y_tick_labels[0].data == '2');
  if (view.n_series == 3) {
    CHECK_NEAR(view.series[1].stroke_width, 4.5, 0);
    CHECK_NEAR(view.series[2].point_colors[0].r, 2, 0);
    CHECK_NEAR(view.series[2].x[2], 3, 0);
  }
  CHECK_STATUS(datamunge_plot_interval_plot(&plot, e, hi, lo, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "interval_plot: bounds must enclose their estimate");
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks rootogram bar placement and whether the fitted line is included. */
static void check_rootograms(void) {
  const double k[] = {0}, o[] = {16}, e[] = {9};
  for (int style = DATAMUNGE_PLOT_ROOTOGRAM_HANGING; style <= DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED; ++style) {
    datamunge_plot_RPlot* scene = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&scene));
    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
    CHECK_OK(datamunge_plot_rootogram(&plot, datamunge_cvec_f64_of(k, 1), datamunge_cvec_f64_of(o, 1),
        datamunge_cvec_f64_of(e, 1), (datamunge_plot_RootogramStyle)style));
    datamunge_plot_PlotView view = {0};
    datamunge_plot_RPlot_view(scene, &view);
    CHECK(view.n_series == (style == DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED ? 1 : 3));
    CHECK(view.n_ablines == 1 && !view.ablines[0].vertical);
    if (view.n_series) {
      CHECK_NEAR(view.series[0].y[0], style == DATAMUNGE_PLOT_ROOTOGRAM_STANDING ? 0 : -1, 0);
      CHECK_NEAR(view.series[0].y[2], style == DATAMUNGE_PLOT_ROOTOGRAM_STANDING ? 4 :
          (style == DATAMUNGE_PLOT_ROOTOGRAM_HANGING ? 3 : 0), 0);
    }
    datamunge_plot_RPlot_free(scene);
  }
}

/** @brief Checks facet layout, embedded NUL labels, shared axes and callback errors. */
static void check_facets(void) {
  datamunge_plot_RPlot* scenes[2] = {NULL, NULL};
  CHECK_OK(datamunge_plot_RPlot_create(&scenes[0]));
  CHECK_OK(datamunge_plot_RPlot_create(&scenes[1]));
  const datamunge_text levels[] = {{"b\0c", 3}, {"b", 1}, {"b\0c", 3}};
  const double xs[] = {0, 10, 1}, ys[] = {0, 20, 10};
  datamunge_plot_SmallMultipleGrid grid;
  const datamunge_plot_SmallMultipleOptions options = {1, true, false, 360, 300, {"Facets", 6}};
  CHECK_OK(datamunge_plot_scatter_facets(datamunge_cvec_f64_of(xs, 3), datamunge_cvec_f64_of(ys, 3),
      levels, 3, panel_at, scenes, &options, &grid));
  CHECK(grid.rows == 2 && grid.columns == 1 && grid.width == 360 && grid.height == 640);
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scenes[0], &view);
  CHECK(view.title.size == 3 && memcmp(view.title.data, levels[0].data, 3) == 0);
  CHECK(view.n_series == 1 && view.series[0].nx == 2 && view.series[0].x[1] == 1);
  CHECK(view.settings->has_x_limits && !view.settings->has_y_limits);
  CHECK_NEAR(view.settings->x_min, -.5, 0);
  CHECK_NEAR(view.settings->x_max, 10.5, 0);
  datamunge_plot_RPlot_view(scenes[1], &view);
  CHECK(view.title.size == 1 && view.settings->has_x_limits);
  CHECK_STATUS(datamunge_plot_small_multiples(levels, 2, panel_at, draw_panel, scenes, NULL, &grid),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "test draw failed");
  datamunge_plot_RPlot_free(scenes[0]);
  datamunge_plot_RPlot_free(scenes[1]);
}

int main(void) {
  const double x[] = {0, 1, 2}, lower[] = {.8, .6, .4}, upper[] = {1, .9, .8};
  const datamunge_cvec_f64 t = datamunge_cvec_f64_of(x, 3);
  const datamunge_cvec_f64 lo = datamunge_cvec_f64_of(lower, 3), hi = datamunge_cvec_f64_of(upper, 3);
  const datamunge_plot_RGB color = {37, 99, 235, .2};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_plot_add_step_ribbon(&plot, t, lo, hi, NAN, color));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_series == 1);
  if (view.n_series == 1) {
    const datamunge_plot_DataSeriesView* band = &view.series[0];
    CHECK(band->filled && band->nx == 12 && band->ny == 12);
    if (band->nx == 12 && band->ny == 12) {
      CHECK_NEAR(band->x[5], 3, 0);
      CHECK_NEAR(band->y[5], .8, 0);
      CHECK_NEAR(band->x[6], 3, 0);
      CHECK_NEAR(band->y[6], .4, 0);
      CHECK_NEAR(band->x[11], 0, 0);
      CHECK_NEAR(band->y[11], .8, 0);
    }
  }
  CHECK_STATUS(datamunge_plot_add_step_ribbon(&plot, t, lo, hi, 2, color), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_step_ribbon: x_end must exceed the last step");
  CHECK_STATUS(datamunge_plot_add_step_ribbon(&plot, t, hi, lo, 3, color), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_step_ribbon: lower above upper");
  datamunge_plot_RPlot_free(scene);
  check_fan();
  check_intervals();
  check_rootograms();
  check_facets();
  return check_finish();
}
