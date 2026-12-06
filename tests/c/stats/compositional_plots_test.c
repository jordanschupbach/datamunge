/** @file compositional_plots_test.c
 *  @brief Native simplex, log-ratio and balance plot checks.
 */
#include "../check.h"

#include <datamunge/stats/compositional.h>
#include <datamunge/stats/compositional_plots.h>
#include <datamunge/stats/glm_plots.h>

/** @brief Verifies both region layers and the center marker for a strided ternary input. */
static void ternary(void) {
  const double values[] = {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1};
  const datamunge_cmat_f64 x = {values + 12, 5, 3, -3, 1};
  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_ternary(&builder, x, labels, NULL, 0, .95));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Ternary diagram");
  CHECK_CONTAINS(scene.subtitle.data, "95% prediction region");
  const datamunge_plot_DataSeriesView* marker = NULL;
  size_t regions = 0;
  for (size_t i = 0; i < scene.n_series; ++i) {
    const datamunge_plot_DataSeriesView* sr = &scene.series[i];
    if (sr->kind == DATAMUNGE_PLOT_KIND_SCATTER && sr->nx == 1) marker = sr;
    if (sr->kind == DATAMUNGE_PLOT_KIND_LINE && sr->nx == 121) ++regions;
  }
  CHECK(regions == 2 && marker != NULL);
  if (marker) {
    double c[3] = {0}, xy[2] = {0};
    CHECK_OK(datamunge_stats_compositional_center(x, c));
    CHECK_OK(datamunge_stats_ternary_xy(c[0], c[1], c[2], xy));
    CHECK_NEAR(marker->x[0], xy[0], 1e-12);
    CHECK_NEAR(marker->y[0], xy[1], 1e-12);
  }
  CHECK_STATUS(datamunge_stats_plot_ternary(&builder, x, labels, NULL, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_plot_ternary(&builder, x, labels, labels, 3, .95), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks biplot group ordering and ray lengths against independent log-ratio variance. */
static void biplot(void) {
  const double values[] = {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1};
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(values, 5, 3);
  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
  const datamunge_text groups[] = {datamunge_text_of("Z"), datamunge_text_of("A"), datamunge_text_of("Z"),
                                  datamunge_text_of("A"), datamunge_text_of("Z")};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_clr_biplot(&builder, x, labels, 3, groups, 5));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "clr biplot");
  CHECK(scene.settings->aspect == 1 && scene.settings->width == 640 && scene.n_series == 6);
  if (scene.n_series >= 3) {
    const datamunge_plot_DataSeriesView ray = scene.series[2];
    CHECK_STR(scene.series[0].label.data, "A");
    CHECK(scene.series[0].nx == 2 && scene.series[1].nx == 3);
    CHECK(ray.kind == DATAMUNGE_PLOT_KIND_SEGMENT && ray.nx == 18);
    if (ray.nx == 18) {
      double variation[9] = {0};
      CHECK_OK(datamunge_stats_variation_matrix(x, variation));
      const double first = hypot(ray.x[1] - ray.x[7], ray.y[1] - ray.y[7]);
      const double second = hypot(ray.x[1] - ray.x[13], ray.y[1] - ray.y[13]);
      CHECK_NEAR(first * first / variation[1], second * second / variation[2], 1e-10);
    }
  }
  CHECK_STATUS(datamunge_stats_plot_clr_biplot(&builder, x, labels, 2, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks tree leaves, six layers per balance, and a malformed partition. */
static void dendrogram(void) {
  const double values[] = {1, 2, 3, 2, 2, 2, 3, 1, 2, 1, 1, 4, 2, 3, 1};
  const double signs[] = {1, 0, -1, 1, -1, -1};
  const double bad[] = {1, 1, -1, -1, 0, 0};
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(values, 5, 3);
  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_balance_dendrogram(&builder, x, datamunge_cmat_f64_of(signs, 3, 2), labels, 3, NULL, 0));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Balance dendrogram");
  CHECK(scene.n_series == 13);
  if (scene.n_series == 13) {
    CHECK(scene.series[5].y[1] > scene.series[5].y[0]);
    CHECK(scene.series[11].y[1] > scene.series[11].y[0]);
    CHECK(scene.series[12].nx == 2);
  }
  CHECK_STATUS(datamunge_stats_plot_balance_dendrogram(&builder, x, datamunge_cmat_f64_of(bad, 3, 2), labels, 3, NULL, 0),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_balance_dendrogram: no balance uses every part");
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  ternary();
  biplot();
  dendrogram();
  return check_finish();
}
