/** @file umap_test.c
 *  @brief Native checks for fuzzy memberships, tie order and seeded UMAP.
 */
#include "../check.h"

#include <datamunge/stats/umap.h>
#include <float.h>

/** @brief Checks retention, smooth neighborhoods and deterministic embedding. */
static void affinities(void) {
  const double x[] = {0, 1, INFINITY, 3, 7};
  const double y[] = {0, 1, 0, 2, 1};
  const double* columns[] = {x, y};
  const uint8_t x_valid[] = {1, 1, 0, 1, 1};
  const uint8_t* valid[] = {x_valid, NULL};
  datamunge_stats_UMAPOptions options = {2, 2, .1, 3, 1, 1.5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
  datamunge_stats_UMAPFit fit = {0};
  CHECK_OK(datamunge_stats_fit_umap(columns, valid, 2, 5, &options, &fit));
  CHECK(fit.observations == 4 && fit.n_components == 2);
  if (fit.observations != 4 || fit.n_components != 2) {
    datamunge_stats_UMAPFit_clear(&fit);
    return;
  }
  CHECK(fit.kept_rows[0] == 0 && fit.kept_rows[1] == 1 && fit.kept_rows[2] == 3 && fit.kept_rows[3] == 4);
  CHECK_NEAR(fit.rhos[0], sqrt(2.0), 1e-15);
  CHECK_NEAR(fit.rhos[3], sqrt(17.0), 1e-15);
  for (size_t i = 0; i < 4; ++i) {
    CHECK(fit.sigmas[i] >= 1e-6);
    CHECK(fit.directed_memberships[i * 4 + i] == 0.0 && fit.fuzzy_memberships[i * 4 + i] == 0.0);
    double sum = 0.0;
    for (size_t j = 0; j < 4; ++j) {
      const double a = fit.directed_memberships[i * 4 + j];
      const double b = fit.directed_memberships[j * 4 + i];
      CHECK_NEAR(fit.fuzzy_memberships[i * 4 + j], a + b - a * b, 1e-15);
      sum += a;
    }
    CHECK_NEAR(sum, 1.0, 1e-5);
  }
  for (size_t i = 0; i < 8; ++i) CHECK(isfinite(fit.embedding[i]));

  datamunge_stats_UMAPFit second = {0};
  options.min_dist = 100;
  CHECK_OK(datamunge_stats_fit_umap(columns, valid, 2, 5, &options, &second));
  CHECK(second.embedding && memcmp(fit.embedding, second.embedding, 8 * sizeof(double)) == 0);
  datamunge_stats_UMAPFit_clear(&fit);
  datamunge_stats_UMAPFit_clear(&second);
  CHECK(!fit.embedding && !fit.fuzzy_memberships && fit.observations == 0);

  options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
  CHECK_OK(datamunge_stats_fit_umap(columns, valid, 2, 5, &options, &fit));
  CHECK(fit.rhos && fit.rhos[0] == 2.0 && fit.rhos[3] == 5.0);
  datamunge_stats_UMAPFit_clear(&fit);
}

/** @brief Checks stable membership selection when more than k neighbors tie. */
static void ties(void) {
  const double x[] = {0, 0, 0, 0, 5};
  const double* columns[] = {x};
  const datamunge_stats_UMAPOptions options = {1, 2, .1, 2, 1, 0, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
  datamunge_stats_UMAPFit fit = {0};
  CHECK_OK(datamunge_stats_fit_umap(columns, NULL, 1, 5, &options, &fit));
  CHECK(fit.observations == 5);
  if (fit.observations == 5) {
    CHECK(fit.rhos[0] == 0.0 && fit.rhos[4] == 5.0);
    CHECK(fit.sigmas[0] == 1e-6);
    CHECK(fit.directed_memberships[1] == 1 && fit.directed_memberships[2] == 1);
    CHECK(fit.directed_memberships[3] == 0 && fit.directed_memberships[4] == 0);
    CHECK(fit.directed_memberships[20] == 1 && fit.directed_memberships[21] == 1 &&
          fit.directed_memberships[22] == 0);
  }
  datamunge_stats_UMAPFit_clear(&fit);
}

/** @brief Checks validation order and arithmetic diagnostics. */
static void invalid(void) {
  const double x[] = {0, DBL_MAX, -DBL_MAX};
  const double y[] = {0, INFINITY, 2};
  const double* columns[] = {x};
  datamunge_stats_UMAPOptions options = {2, 2, .1, 1, 1, 5, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
  datamunge_stats_UMAPFit fit = {0};
  CHECK_STATUS(datamunge_stats_umap_check(1, 2001, &options), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_stats_fit_umap(columns, NULL, 1, 3, &options, &fit), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "UMAP: distance overflow");
  columns[0] = y;
  CHECK_STATUS(datamunge_stats_fit_umap(columns, NULL, 1, 3, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "embedding: nonfinite feature");
  CHECK_STATUS(datamunge_stats_fit_umap(columns, NULL, 1, 2, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UMAP: not enough complete observations for the requested n_neighbors");
  CHECK(!fit.kept_rows && !fit.embedding && fit.observations == 0);
  options.negative_sample_rate = INFINITY;
  CHECK_STATUS(datamunge_stats_umap_check(1, 3, &options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UMAP: finite options");
}

/** @brief Checks grouped plot coordinate order and shared marker shape. */
static void grouped_plot(void) {
  const double points[] = {0, 1, 2, 3, 4, 5};
  const datamunge_text labels[] = {datamunge_text_of("z"), datamunge_text_of("a"), datamunge_text_of("z")};
  const datamunge_cmat_f64 coordinates = {points + 4, 3, 2, -2, 1};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_umap_plot_embedding(&builder, coordinates, 1, 0, labels, 3));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "UMAP");
  CHECK_STR(scene.x_label.data, "Dim2");
  CHECK_STR(scene.y_label.data, "Dim1");
  CHECK(scene.n_series == 2);
  if (scene.n_series == 2) {
    CHECK_STR(scene.series[0].label.data, "a");
    CHECK_STR(scene.series[1].label.data, "z");
    CHECK(scene.series[0].marker_shape == scene.series[1].marker_shape);
    CHECK(scene.series[1].x[0] == 5 && scene.series[1].x[1] == 1);
  }
  CHECK_STATUS(datamunge_stats_umap_plot_embedding(&builder, coordinates, 1, 0, labels, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_umap_plot_embedding(&builder, coordinates, 0, 2, labels, 3), DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  affinities();
  ties();
  invalid();
  grouped_plot();
  return check_finish();
}
