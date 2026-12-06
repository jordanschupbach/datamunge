/** @file sammon_mapping_test.c
 *  @brief Native Sammon mapping tests for seeded fitting, validation and plots.
 */
#include "../check.h"

#include <datamunge/stats/sammon_mapping.h>

/** @brief Checks row retention, seeded initialization, convergence and both input metrics. */
static void fit_embedding(void) {
  const double x[] = {0, 1, 400, 2};
  const double y[] = {0, 1, 800, 3};
  const double* columns[] = {x, y};
  const uint8_t x_valid[] = {1, 1, 0, 1};
  const uint8_t* valid[] = {x_valid, NULL};
  const double seeded[] = {
      0x1.ce05677bc0f91p-8, 0x1.a7f58606369adp-7, -0x1.783d203258f13p-8,
      0x1.04d18702f5fecp-8, -0x1.38642dffe0c2ap-6, 0x1.6e8732d86c472p-7};
  datamunge_stats_SammonMappingOptions options = {2, .3, 0, 1e-9, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
  datamunge_stats_SammonMappingFit fit = {0};
  CHECK_OK(datamunge_stats_fit_sammon_mapping(columns, valid, 2, 4, &options, &fit));
  CHECK(fit.observations == 3 && fit.n_components == 2 && fit.kept_rows && fit.embedding);
  if (fit.observations != 3 || fit.n_components != 2 || !fit.kept_rows || !fit.embedding) {
    datamunge_stats_SammonMappingFit_clear(&fit);
    return;
  }
  CHECK(fit.iterations_run == 0);
  CHECK(fit.kept_rows[0] == 0 && fit.kept_rows[1] == 1 && fit.kept_rows[2] == 3);
  for (size_t i = 0; i < sizeof(seeded) / sizeof(seeded[0]); ++i) CHECK_NEAR(fit.embedding[i], seeded[i], 1e-16);
  const double euclidean_stress = fit.stress;
  datamunge_stats_SammonMappingFit_clear(&fit);
  CHECK(!fit.embedding && !fit.kept_rows && fit.observations == 0);
  options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
  CHECK_OK(datamunge_stats_fit_sammon_mapping(columns, valid, 2, 4, &options, &fit));
  const double manhattan_stress = fit.stress;
  CHECK(manhattan_stress > euclidean_stress);
  datamunge_stats_SammonMappingFit_clear(&fit);
  options.max_iterations = 100;
  CHECK_OK(datamunge_stats_fit_sammon_mapping(columns, valid, 2, 4, &options, &fit));
  CHECK(fit.iterations_run > 0 && fit.iterations_run <= options.max_iterations);
  CHECK(fit.stress < manhattan_stress && fit.stress < 1e-4);
  datamunge_stats_SammonMappingFit_clear(&fit);

  const double duplicated[] = {0, 0, 1, 2};
  columns[0] = duplicated;
  options.n_components = 1;
  CHECK_OK(datamunge_stats_fit_sammon_mapping(columns, NULL, 1, 4, &options, &fit));
  CHECK(isfinite(fit.stress) && fit.observations == 4);
  datamunge_stats_SammonMappingFit_clear(&fit);
}

/** @brief Checks model errors and the empty result after a failed fit. */
static void validation(void) {
  const double x[] = {1, 2};
  const double* columns[] = {x};
  datamunge_stats_SammonMappingOptions options = {1, .3, 2, 1e-9, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
  datamunge_stats_SammonMappingFit fit = {0};
  CHECK_STATUS(datamunge_stats_sammon_mapping_check(0, &options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_sammon_mapping_check(1, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_fit_sammon_mapping(NULL, NULL, 1, 2, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_fit_sammon_mapping(NULL, NULL, 1, 0, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_fit_sammon_mapping(columns, NULL, 1, SIZE_MAX, &options, &fit), DATAMUNGE_LENGTH_ERROR);
  options.n_components = 2;
  CHECK_STATUS(datamunge_stats_fit_sammon_mapping(columns, NULL, 1, 2, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SammonMapping: n_components must be less than the number of complete observations");
  CHECK(!fit.kept_rows && !fit.embedding && fit.observations == 0);
  options.n_components = 0;
  CHECK_STATUS(datamunge_stats_sammon_mapping_check(1, &options), DATAMUNGE_INVALID_ARGUMENT);
  options.n_components = 1;
  options.learning_rate = 0;
  CHECK_STATUS(datamunge_stats_sammon_mapping_check(1, &options), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_SammonMappingFit_clear(NULL);
}

/** @brief Checks reversed striding, sorted groups and axis diagnostics. */
static void plot_embedding(void) {
  const double data[] = {0, 1, 2, 3, 4, 5};
  const datamunge_cmat_f64 view = {data + 4, 3, 2, -2, 1};
  const datamunge_text labels[] = {datamunge_text_of("z"), datamunge_text_of("a"), datamunge_text_of("z")};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_sammon_mapping_plot_embedding(&builder, view, 1, 0, labels, 3));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Sammon Mapping");
  CHECK_STR(scene.x_label.data, "Dim2");
  CHECK_STR(scene.y_label.data, "Dim1");
  CHECK(scene.n_series == 2);
  if (scene.n_series == 2) {
    CHECK_STR(scene.series[0].label.data, "a");
    CHECK_STR(scene.series[1].label.data, "z");
    CHECK(scene.series[1].x[0] == 5 && scene.series[1].x[1] == 1);
  }
  CHECK_STATUS(datamunge_stats_sammon_mapping_plot_embedding(&builder, view, 0, 2, labels, 3), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_stats_sammon_mapping_plot_embedding(&builder, view, 0, 1, labels, 0), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  fit_embedding();
  validation();
  plot_embedding();
  return check_finish();
}
