/** @file spectral_plots_test.c
 *  @brief Checks native Laplacian spectra and spectral diagnostic scenes.
 */
#include <datamunge/stats/spectral_plots.h>

#include "../check.h"

/** @brief Validates eigenvalue order, strides, and the eigengap tie rule. */
static void spectrum(void) {
  const double weights[] = {9, 1, 0, 1, 3, 1, 0, 1, 8};
  double eigenvalues[] = {-1, -1, -1, -1, -1};
  const datamunge_cmat_f64 affinity = {weights + 8, 3, 3, -3, -1};
  CHECK_OK(datamunge_stats_normalized_laplacian_spectrum(affinity, (datamunge_vec_f64){eigenvalues, 3, 2}));
  CHECK_NEAR(eigenvalues[0], 0, 1e-12);
  CHECK_NEAR(eigenvalues[2], 1, 1e-12);
  CHECK_NEAR(eigenvalues[4], 2, 1e-12);
  CHECK(eigenvalues[1] == -1 && eigenvalues[3] == -1);
  size_t k = 0;
  const double tied[] = {0, 1, 2.0};
  CHECK_OK(datamunge_stats_eigengap_index((datamunge_cvec_f64){tied, 3, 1}, SIZE_MAX, &k));
  CHECK(k == 1);
  CHECK_OK(datamunge_stats_eigengap_index((datamunge_cvec_f64){eigenvalues, 3, 2}, 0, &k));
  CHECK(k == 1);
  CHECK_STATUS(datamunge_stats_eigengap_index(datamunge_cvec_f64_of(tied, 1), 2, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "eigengap_index: need at least two eigenvalues");
  const double uneven[] = {0, 1, 2, 0};
  CHECK_STATUS(datamunge_stats_normalized_laplacian_spectrum(datamunge_cmat_f64_of(uneven, 2, 2),
      datamunge_vec_f64_of(eigenvalues, 2)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normalized_laplacian_spectrum: affinity must be symmetric");
}

/** @brief Checks the gap marker, tick labels, and subtitle. */
static void gap_plot(void) {
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const double values[] = {0, .01, .9, 1};
  CHECK_OK(datamunge_stats_plot_eigengap(&builder, datamunge_cvec_f64_of(values, 4), 3));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "gap after λ2 (0.01 → 0.9): suggests 2 clusters");
  CHECK(view.n_x_tick_labels == 4 && view.n_series == 3);
  if (view.n_x_tick_labels == 4) CHECK_STR(view.x_tick_labels[3].data, "4");
  if (view.n_series == 3) {
    CHECK_STR(view.series[2].label.data, "largest gap");
    CHECK(view.series[2].x[0] == 2.5 && view.series[2].y[1] == .9);
  }
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks stable grouping, labels, and plotted affinities. */
static void affinity_plot(void) {
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const double weights[] = {0, 1, 0, 1, 0, .2, 0, .2, 0};
  const size_t labels[] = {2, 2, 1};
  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
  const datamunge_cmat_f64 affinity = datamunge_cmat_f64_of(weights, 3, 3);
  CHECK_OK(datamunge_stats_plot_affinity_matrix(&builder, affinity, datamunge_cvec_sz_of(labels, 3), names, 3));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "mean affinity within clusters 1, between clusters 0.1");
  CHECK(view.n_x_tick_labels == 3);
  if (view.n_x_tick_labels == 3) {
    CHECK_STR(view.x_tick_labels[0].data, "c");
    CHECK_STR(view.x_tick_labels[1].data, "a");
    CHECK_STR(view.x_tick_labels[2].data, "b");
  }
  CHECK_STATUS(datamunge_stats_plot_affinity_matrix(&builder, affinity, datamunge_cvec_sz_of(labels, 3), names, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_affinity_matrix: one name per vertex");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks embedding layers with signed coordinate strides and names. */
static void embedding_plot(void) {
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const double data[] = {1, 0, 0, 1};
  const size_t labels[] = {0, 1};
  const datamunge_text names[] = {datamunge_text_of("α"), datamunge_text_of("β")};
  const datamunge_cmat_f64 coordinates = {data + 2, 2, 2, -2, 1};
  CHECK_OK(datamunge_stats_plot_spectral_embedding(&builder, coordinates, datamunge_cvec_sz_of(labels, 2), 0, 1, names, 2));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "2 clusters; columns 1 and 2 of the embedding");
  CHECK(view.settings->aspect == 1 && view.n_series == 5);
  if (view.n_series == 5) {
    CHECK(view.series[0].nx == 97 && view.series[0].x[0] == 1 && view.series[0].y[0] == 0);
    CHECK(view.series[1].x[0] == 0 && view.series[1].y[0] == 1);
    CHECK(view.series[2].x[0] == 1 && view.series[2].y[0] == 0);
    CHECK_STR(view.series[3].label.data, "α");
  }
  CHECK_STATUS(datamunge_stats_plot_spectral_embedding(&builder, coordinates, datamunge_cvec_sz_of(labels, 1),
      0, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_spectral_embedding: one label per point required");
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  spectrum();
  gap_plot();
  affinity_plot();
  embedding_plot();
  return check_finish();
}
