/** @file density_layers_test.c
 *  @brief Native KDE, hexbin, ellipse and marginal plot checks.
 */
#include "../check.h"

#include <datamunge/plot/density_layers.h>

/** @brief Checks strided KDE input and density thresholds. */
static void kernels(void) {
  const double data[] = {0, 0, 1, 0, 0, 1, 1, 1};
  const datamunge_cvec_f64 x = {data, 4, 2}, y = {data + 1, 4, 2};
  const double sample[] = {1, -1}, grid[] = {0, 2}, p[] = {.5, .95};
  double values[2] = {0};
  CHECK_OK(datamunge_plot_kernel_density((datamunge_cvec_f64){sample + 1, 2, -1},
      datamunge_cvec_f64_of(grid, 2), 1, values));
  CHECK_NEAR(values[0], .24197072451914337, 1e-15);
  CHECK(values[1] > 0 && values[1] < values[0]);
  const double constant[] = {2, 2, 2};
  CHECK_OK(datamunge_plot_silverman_bandwidth(datamunge_cvec_f64_of(constant, 3), values));
  CHECK_NEAR(values[0], .9 * pow(3, -.2), 1e-15);

  datamunge_plot_Density2D density = {0};
  CHECK_OK(datamunge_plot_kernel_density_2d(x, y, 9, .5, .75, &density));
  CHECK(density.n == 9 && density.point_count == 4 && density.z && density.at_points);
  if (density.n == 9) {
    CHECK(density.x[0] == -1.5 && density.x[8] == 2.5);
    CHECK(density.y[0] == -2.25 && density.y[8] == 3.25);
    CHECK(density.z[4 * 9 + 4] > density.z[0]);
    CHECK_NEAR(density.at_points[0], density.at_points[3], 1e-15);
    CHECK_OK(datamunge_plot_density_levels(datamunge_cvec_f64_of(density.at_points, 4), datamunge_cvec_f64_of(p, 2), values));
    CHECK(values[0] >= values[1]);
  }
  datamunge_plot_Density2D_clear(&density);
  CHECK(density.n == 0 && density.z == NULL);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_plot_add_density_contours(&builder, x, y, datamunge_cvec_f64_of(p, 2),
      (datamunge_plot_RGB){0, 0, 0, 1}, 1.5, &density));
  CHECK(density.n == 60 && density.point_count == 4);
  datamunge_plot_Density2D_clear(&density);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks ordered integer counts and the corresponding polygon layers. */
static void bins_and_ellipse(void) {
  const double raw[] = {0, .01, 1};
  const datamunge_cvec_f64 points = datamunge_cvec_f64_of(raw, 3);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  datamunge_plot_HexbinResult result = {0};
  CHECK_OK(datamunge_plot_add_hexbin(&builder, points, points, (datamunge_plot_HexbinOptions){2, true, NULL, false, {0}},
      &result));
  CHECK(result.count == 2 && result.width == .5 && result.height == 1);
  if (result.count == 2) {
    CHECK(result.cells[0].x == 0 && result.cells[0].y == 0 && result.cells[0].count == 2);
    CHECK(result.cells[1].x == 1 && result.cells[1].y == 1 && result.cells[1].count == 1);
  }
  datamunge_plot_HexbinResult_clear(&result);
  CHECK(result.cells == NULL && result.count == 0);
  CHECK_OK(datamunge_plot_hexbin(points, points, 1000000, &result));
  CHECK(result.count == 3 && result.cells[0].count == 1 && result.cells[2].count == 1);
  datamunge_plot_HexbinResult_clear(&result);
  CHECK_STATUS(datamunge_plot_hexbin(points, points, SIZE_MAX, &result), DATAMUNGE_OVERFLOW);
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK(scene.n_series == 2);
  if (scene.n_series == 2)
    CHECK(scene.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && scene.series[0].nx == 6);

  const double center[] = {0, 0}, covariance[] = {4, 0, 1};
  double x[73], y[73], radius;
  CHECK_OK(datamunge_plot_ellipse_radius(.95, &radius));
  CHECK_NEAR(radius, 2.447746830680816, 1e-14);
  CHECK_OK(datamunge_plot_ellipse_points(center, covariance, 1, 3, x, y));
  CHECK(x[0] == 2 && y[0] == 0 && x[2] == 0 && y[2] == 1 && x[8] == x[0] && y[8] == y[0]);
  CHECK_OK(datamunge_plot_add_ellipse(&builder, points, points, .95, DATAMUNGE_PLOT_ELLIPSE_MEAN,
      (datamunge_plot_RGB){20, 30, 40, 1}, .4, x, y));
  CHECK(x[0] == x[72] && y[0] == y[72]);
  CHECK_STATUS(datamunge_plot_ellipse_radius(1, &radius), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks ridge order and both marginal profile modes. */
static void profiles(void) {
  const double x[] = {0, 0, 1, 2}, y[] = {0, 2, 4, 4};
  const datamunge_cvec_f64 groups[] = {datamunge_cvec_f64_of(x, 4), datamunge_cvec_f64_of(y, 4)};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_plot_add_ridgeline(&builder, groups, 2, NULL, 0,
      (datamunge_plot_RidgelineOptions){1.4, 0, 12, NULL, 0, .75, true}));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK(scene.n_series == 4 && scene.n_y_tick_labels == 2);
  if (scene.n_series == 4 && scene.n_y_tick_labels == 2) {
    CHECK(scene.series[0].y[0] == 1 && scene.series[2].y[0] == 0);
    CHECK(scene.series[0].nx == 18 && scene.series[1].nx == 16);
    CHECK_STR(scene.y_tick_labels[0].data, "1");
    CHECK_STR(scene.y_tick_labels[1].data, "2");
  }
  datamunge_plot_RPlot_free(plot);

  for (int smooth = 0; smooth < 2; ++smooth) {
    plot = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    if (!plot) return;
    builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_plot_marginal_plot(&builder, groups[0], (datamunge_cvec_f64){y + 3, 4, -1},
        (datamunge_plot_MarginalOptions){smooth != 0, 2, .22, {37,99,235,.6}, {100,116,139,1}}));
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK(!scene.settings->show_grid && scene.settings->y_max > 4);
    CHECK(scene.n_series == (smooth ? 3 : 5));
    if (scene.n_series) {
      const datamunge_plot_DataSeriesView scatter = scene.series[scene.n_series - 1];
      CHECK(scatter.kind == DATAMUNGE_PLOT_KIND_SCATTER && scatter.nx == 4 && scatter.y[0] == 4);
    }
    datamunge_plot_RPlot_free(plot);
  }
}

int main(void) {
  kernels();
  bins_and_ellipse();
  profiles();
  return check_finish();
}
