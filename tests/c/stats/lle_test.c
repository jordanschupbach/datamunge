/** @file lle_test.c
 *  @brief Checks local reconstruction, components, embedding cost and scene output.
 */
#include <datamunge/stats/lle.h>

#include "../check.h"

static void reconstruction(void) {
  const double points[] = {-1, 1, 0};
  const datamunge_cvec_f64 neighbors[] = {{points + 1, 1, 1}, {points, 1, 1}};
  double output[] = {0, 9, 0};
  const datamunge_vec_f64 weights = {output, 2, 2};
  const datamunge_cvec_f64 point = datamunge_cvec_f64_of(points + 2, 1);
  CHECK_OK(datamunge_stats_lle_reconstruction_weights(point, neighbors, 2, 0, weights));
  CHECK(output[0] == .5 && output[1] == 9 && output[2] == .5);
  CHECK_STATUS(datamunge_stats_lle_reconstruction_weights(point, neighbors, 0, 0, weights), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lle_reconstruction_weights: no neighbours");
  CHECK_STATUS(datamunge_stats_lle_reconstruction_weights(point, neighbors, 2, -1, weights), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lle_reconstruction_weights: regularization must be non-negative");
  const datamunge_cvec_f64 empty[] = {{0}, {0}};
  CHECK_OK(datamunge_stats_lle_reconstruction_weights((datamunge_cvec_f64){0}, empty, 2, 0, weights));
  CHECK(output[0] == .5 && output[2] == .5);
}

static void disconnected(void) {
  const double x[] = {0, 1, 2, NAN, 12, 13, 14};
  const uint8_t mask[] = {1, 1, 1, 0, 1, 1, 1};
  const double* values[] = {x};
  const uint8_t* valid[] = {mask};
  const datamunge_stats_LLEOptions options = {1, 2, 1e-3, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_LLEFit fit = {0};
  CHECK_OK(datamunge_stats_fit_lle(values, valid, 1, 7, &options, &fit));
  if (!fit.embedding) return;
  CHECK(fit.observations == 6 && fit.n_components == 1 && fit.connected_components == 2);
  CHECK(fit.kept_rows[3] == 4 && fit.kept_rows[5] == 6);
  CHECK(fit.neighbors[2] == 0 && fit.neighbors[3] == 2);
  CHECK(fit.component_labels[0] == 0 && fit.component_labels[3] == 1);
  CHECK(fit.eigenvalues[4] == 0 && fit.eigenvalues[5] == 0);
  datamunge_cvec_sz neighbors[6];
  datamunge_cvec_f64 weights[6];
  double norm = 0, first = 0, second = 0;
  for (size_t i = 0; i < 6; ++i) {
    neighbors[i] = datamunge_cvec_sz_of(fit.neighbors + i * 2, 2);
    weights[i] = datamunge_cvec_f64_of(fit.weights + i * 2, 2);
    CHECK_NEAR(weights[i].data[0] + weights[i].data[1], 1, 1e-12);
    norm += fit.embedding[i] * fit.embedding[i];
    if (i < 3) first += fit.embedding[i];
    else second += fit.embedding[i];
  }
  CHECK_NEAR(norm, 1, 1e-12);
  CHECK_NEAR(first, 0, 1e-12);
  CHECK_NEAR(second, 0, 1e-12);
  double cost = 0;
  CHECK_OK(datamunge_stats_lle_cost(neighbors, weights, 6, datamunge_cvec_f64_of(fit.embedding, 6), &cost));
  CHECK_NEAR(cost, fit.eigenvalues[3], 1e-12);
  const double constant[] = {1, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_lle_cost(neighbors, weights, 6, datamunge_cvec_f64_of(constant, 6), &cost),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LLE::cost: values must not be constant");
  datamunge_stats_LLEFit_clear(&fit);
  CHECK(!fit.embedding && !fit.weights && fit.connected_components == 0);
  CHECK_STATUS(datamunge_stats_fit_lle(values, valid, 1, 2, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LLE: need at least n_neighbors + 1 complete observations");
}

static void plot(void) {
  const double data[] = {0, 1, 2, 3, 4, 5};
  const datamunge_text labels[] = {datamunge_text_of("β"), datamunge_text_of("a"), datamunge_text_of("β")};
  const datamunge_cmat_f64 view = {data + 4, 3, 2, -2, 1};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_lle_plot_embedding(&builder, view, 0, 1, labels, 3));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Locally Linear Embedding");
  CHECK_STR(scene.x_label.data, "Dim1");
  CHECK(scene.n_series == 2);
  if (scene.n_series == 2) {
    CHECK_STR(scene.series[0].label.data, "a");
    CHECK(scene.series[1].x[0] == 4 && scene.series[1].x[1] == 0);
  }
  CHECK_STATUS(datamunge_stats_lle_plot_embedding(&builder, view, 0, 1, labels, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_lle_plot_embedding(&builder, view, 2, 1, labels, 3), DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  reconstruction();
  disconnected();
  plot();
  return check_finish();
}
