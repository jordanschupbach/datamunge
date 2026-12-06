/** @file tsne_test.c
 *  @brief Native t-SNE tests for affinity calibration, trace sampling and plots.
 */
#include "../check.h"

#include <datamunge/stats/tsne.h>
#include <float.h>

/** @brief Independently evaluates the final unexaggerated KL divergence. */
static double measured_loss(const datamunge_stats_TSNEFit* fit) {
  const size_t n = fit->observations;
  double weights[16] = {0};
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (i != j) {
        const double dx = fit->embedding[2 * i] - fit->embedding[2 * j];
        const double dy = fit->embedding[2 * i + 1] - fit->embedding[2 * j + 1];
        weights[i * n + j] = 1.0 / (1 + dx * dx + dy * dy);
        sum += weights[i * n + j];
      }
  double value = 0.0;
  for (size_t i = 0; i < n * n; ++i) {
    const double p = fit->joint_probabilities[i];
    if (p > 0.0) value += p * log(p * sum / weights[i]);
  }
  return value;
}

/** @brief Checks the complete-row fit and sampled optimization state. */
static void fit_and_trace(void) {
  const double x[] = {0, 1, INFINITY, 3, 7};
  const double* columns[] = {x};
  const uint8_t x_valid[] = {1, 1, 0, 1, 1};
  const uint8_t* valid[] = {x_valid};
  const size_t captures[] = {7, 2, 0, 2, 100, SIZE_MAX};
  datamunge_stats_TSNEOptions options = {2, 2, 7, 20, 4, 3, .5, .8, 4,
      DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42, 3, captures, sizeof(captures) / sizeof(captures[0])};
  datamunge_stats_TSNEFit fit = {0};
  CHECK_OK(datamunge_stats_fit_tsne(columns, valid, 1, 5, &options, &fit));
  CHECK(fit.observations == 4 && fit.n_components == 2);
  if (fit.observations != 4 || fit.n_components != 2) {
    datamunge_stats_TSNEFit_clear(&fit);
    return;
  }
  CHECK(fit.kept_rows[0] == 0 && fit.kept_rows[1] == 1 && fit.kept_rows[2] == 3 && fit.kept_rows[3] == 4);
  double joint_sum = 0;
  for (size_t i = 0; i < 4; ++i) {
    double row_sum = 0;
    CHECK_NEAR(fit.achieved_perplexity[i], 2.0, 2e-5);
    CHECK(fit.conditional_probabilities[i * 4 + i] == 0);
    CHECK(fit.joint_probabilities[i * 4 + i] == 0);
    for (size_t j = 0; j < 4; ++j) {
      const double p = fit.conditional_probabilities[i * 4 + j];
      const double q = fit.conditional_probabilities[j * 4 + i];
      CHECK_NEAR(fit.joint_probabilities[i * 4 + j], (p + q) / 8.0, 1e-15);
      joint_sum += fit.joint_probabilities[i * 4 + j];
      row_sum += p;
    }
    CHECK_NEAR(row_sum, 1.0, 1e-14);
  }
  CHECK_NEAR(joint_sum, 1.0, 1e-14);
  CHECK(fit.phase_change == 3);
  CHECK(fit.trace_count == 4);
  if (fit.trace_count == 4) {
    CHECK(fit.trace_iterations[0] == 0 && fit.trace_iterations[1] == 3 &&
          fit.trace_iterations[2] == 6 && fit.trace_iterations[3] == 7);
    CHECK_NEAR(fit.loss[3], measured_loss(&fit), 1e-12);
  }
  CHECK(fit.snapshot_count == 3);
  if (fit.snapshot_count == 3) {
    CHECK(fit.snapshot_iterations[0] == 0 && fit.snapshot_iterations[1] == 2 && fit.snapshot_iterations[2] == 7);
    CHECK_NEAR(fit.snapshots[0][0], 0x1.ce05677bc0f91p-8, 1e-16);
    CHECK(memcmp(fit.snapshots[2], fit.embedding, 8 * sizeof(double)) == 0);
  }
  datamunge_stats_TSNEFit_clear(&fit);
  CHECK(!fit.snapshots && !fit.embedding && fit.snapshot_count == 0);
  options.trace_every = 0;
  options.max_iterations = 0;
  options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
  CHECK_OK(datamunge_stats_fit_tsne(columns, valid, 1, 5, &options, &fit));
  CHECK(!fit.trace_count && !fit.loss && fit.snapshot_count == 1);
  CHECK(fit.embedding && fabs(fit.embedding[0] - 0x1.ce05677bc0f91p-8) < 1e-16);
  datamunge_stats_TSNEFit_clear(&fit);
}

/** @brief Checks legacy validation and overflow diagnostics. */
static void invalid(void) {
  const double x[] = {DBL_MAX, -DBL_MAX, 0, 1};
  const double y[] = {INFINITY, 1, 2, 3};
  const double* columns[] = {x};
  datamunge_stats_TSNEOptions options = {2, 2, 1, 20, 4, 3, .5, .8, 4,
      DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42, 0, NULL, 0};
  datamunge_stats_TSNEFit fit = {0};
  CHECK_STATUS(datamunge_stats_tsne_check(1, 2001, &options), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_stats_tsne_check(1001, 4, &options), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_stats_fit_tsne(columns, NULL, 1, 4, &options, &fit), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "TSNE: distance overflow");
  columns[0] = y;
  CHECK_STATUS(datamunge_stats_fit_tsne(columns, NULL, 1, 4, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "embedding: nonfinite feature");
  CHECK_STATUS(datamunge_stats_fit_tsne(columns, NULL, 1, 1, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TSNE: fewer than 2 complete observations");
  CHECK(!fit.kept_rows && !fit.embedding && fit.observations == 0);
  options.learning_rate = NAN;
  CHECK_STATUS(datamunge_stats_tsne_check(1, 4, &options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "embedding: learning rate");

  const double z[] = {0, 1, 2, 3};
  const size_t captures[] = {0, 1};
  columns[0] = z;
  options.learning_rate = DBL_MAX;
  options.early_exaggeration = DBL_MAX;
  options.trace_every = 1;
  options.snapshot_iterations = captures;
  options.snapshot_count = 2;
  CHECK_STATUS(datamunge_stats_fit_tsne(columns, NULL, 1, 4, &options, &fit), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "TSNE: nonfinite embedding");
  CHECK(!fit.kept_rows && !fit.embedding && !fit.snapshots && !fit.loss);
}

/** @brief Checks sorted group colors and uniform glyphs through the native plot API. */
static void grouped_plot(void) {
  const double points[] = {0, 1, 2, 3, 4, 5};
  const datamunge_text labels[] = {datamunge_text_of("β"), datamunge_text_of("a"), datamunge_text_of("β")};
  const datamunge_cmat_f64 coordinates = {points + 4, 3, 2, -2, 1};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_tsne_plot_embedding(&builder, coordinates, 1, 0, labels, 3));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "t-SNE Embedding");
  CHECK_STR(scene.x_label.data, "Dim2");
  CHECK_STR(scene.y_label.data, "Dim1");
  CHECK(scene.n_series == 2);
  if (scene.n_series == 2) {
    CHECK_STR(scene.series[0].label.data, "a");
    CHECK_STR(scene.series[1].label.data, "β");
    CHECK(scene.series[0].marker_shape == scene.series[1].marker_shape);
    CHECK(scene.series[1].x[0] == 5 && scene.series[1].x[1] == 1);
  }
  CHECK_STATUS(datamunge_stats_tsne_plot_embedding(&builder, coordinates, 1, 0, labels, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_tsne_plot_embedding(&builder, coordinates, 0, 2, labels, 3), DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  fit_and_trace();
  invalid();
  grouped_plot();
  return check_finish();
}
