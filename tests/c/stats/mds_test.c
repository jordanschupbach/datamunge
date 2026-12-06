/** @file mds_test.c
 *  @brief Exercises native classical scaling, retained indices and the plot scenes.
 */
#include <datamunge/stats/mds.h>

#include "../check.h"

static void rectangle(void) {
  const double x[] = {0, 4, NAN, 4, 0};
  const double y[] = {0, 0, 17, 3, 3};
  const uint8_t mask[] = {1, 1, 0, 1, 1};
  const double* features[] = {x, y};
  const uint8_t* valid[] = {mask, NULL};
  const datamunge_stats_MDSOptions options = {2, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_MDSFit fit = {0};
  CHECK_OK(datamunge_stats_fit_mds(features, valid, 2, 5, &options, &fit));
  if (!fit.embedding) return;
  CHECK(fit.observations == 4 && fit.n_components == 2);
  CHECK(fit.kept_rows[2] == 3 && fit.kept_rows[3] == 4);
  CHECK_NEAR(fit.eigenvalues[0], 16, 1e-12);
  CHECK_NEAR(fit.eigenvalues[1], 9, 1e-12);
  CHECK_NEAR(fit.gram[2], -6.25, 1e-12);
  CHECK_NEAR(fit.goodness_of_fit, 1, 1e-12);
  const datamunge_cmat_f64 distance = datamunge_cmat_f64_of(fit.dissimilarities, 4, 4);
  const datamunge_cmat_f64 embedding = datamunge_cmat_f64_of(fit.embedding, 4, 2);
  const datamunge_cvec_f64 eigen = datamunge_cvec_f64_of(fit.eigenvalues, 4);
  const datamunge_cvec_sz kept = datamunge_cvec_sz_of(fit.kept_rows, 4);
  datamunge_stats_MDSSpectrumRow spectrum[4];
  CHECK_OK(datamunge_stats_mds_spectrum(eigen, 2, spectrum));
  CHECK_NEAR(spectrum[0].positive_share, 16.0 / 25, 1e-12);
  CHECK(spectrum[1].retained == 1 && spectrum[2].retained == 0);
  datamunge_stats_MDSDimensionRow path[2];
  CHECK_OK(datamunge_stats_mds_dimension_diagnostics(distance, embedding, eigen, path));
  CHECK_NEAR(path[0].strain_squared, 81, 1e-12);
  CHECK_NEAR(path[0].relative_strain, 9 / sqrt(337.0), 1e-12);
  CHECK_NEAR(path[1].relative_distance_error, 0, 1e-12);
  datamunge_stats_MDSPair pairs[6];
  CHECK_OK(datamunge_stats_mds_pair_distances(distance, embedding, kept, 0, pairs, 6));
  CHECK(pairs[1].row_i == 0 && pairs[1].row_j == 3 && pairs[1].dissimilarity == 5);
  CHECK_NEAR(pairs[1].embedded_distance, 5, 1e-12);
  CHECK_NEAR(pairs[1].residual, 0, 1e-12);
  CHECK_STATUS(datamunge_stats_mds_pair_distances(distance, embedding, kept, 3, pairs, 6), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_stats_mds_pair_distances(distance, embedding, kept, 0, pairs, 5), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    const datamunge_text groups[] = {datamunge_text_of("β"), datamunge_text_of("a"), datamunge_text_of("β"),
                                     datamunge_text_of("a")};
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_mds_plot_embedding(&builder, embedding, 0, 1, groups, 4));
    datamunge_plot_PlotView scene;
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK_STR(scene.title.data, "Multidimensional Scaling");
    CHECK(scene.n_series == 2);
    if (scene.n_series == 2) {
      CHECK_STR(scene.series[0].label.data, "a");
      CHECK(scene.series[0].nx == 2 && scene.series[0].x[0] == fit.embedding[2]);
      CHECK(scene.series[1].marker_shape == DATAMUNGE_PLOT_MARKER_TRIANGLE);
    }
  }
  datamunge_plot_RPlot_free(plot);
  plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_mds_plot_shepard(&builder, distance, embedding, 0));
    datamunge_plot_PlotView scene;
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK_STR(scene.title.data, "Shepard plot");
    CHECK(scene.n_series == 2 && scene.settings->x_max == scene.settings->y_max);
    CHECK_NEAR(scene.settings->x_max, 5.25, 1e-12);
  }
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_MDSFit_clear(&fit);
  CHECK(!fit.gram && !fit.embedding && !fit.kept_rows && fit.observations == 0);
}

static void non_euclidean(void) {
  const double d[] = {0, 1, 2, 1, 1, 0, 1, 2, 2, 1, 0, 1, 1, 2, 1, 0};
  const datamunge_cmat_f64 distance = {d + 15, 4, 4, -4, -1};
  datamunge_stats_MDSFit fit = {0};
  CHECK_OK(datamunge_stats_mds_from_distances(distance, 3, &fit));
  if (fit.embedding) {
    CHECK_NEAR(fit.eigenvalues[0], 2, 1e-12);
    CHECK_NEAR(fit.eigenvalues[3], -1, 1e-12);
    CHECK_NEAR(fit.goodness_of_fit, 1, 1e-12);
    datamunge_stats_MDSSpectrumRow rows[4];
    CHECK_OK(datamunge_stats_mds_spectrum(datamunge_cvec_f64_of(fit.eigenvalues, 4), 3, rows));
    CHECK(rows[3].significant_negative == 1);
    CHECK_NEAR(rows[3].absolute_share, .2, 1e-12);
  }
  datamunge_stats_MDSFit_clear(&fit);
  const double bad[] = {0, 1, 2, 0};
  CHECK_STATUS(datamunge_stats_mds_from_distances(datamunge_cmat_f64_of(bad, 2, 2), 1, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MDS: dissimilarities must be symmetric");
  CHECK(!fit.dissimilarities && !fit.eigenvalues);
  const double big[] = {0, 1e308, 1e308, 0};
  CHECK_STATUS(datamunge_stats_mds_from_distances(datamunge_cmat_f64_of(big, 2, 2), 1, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MDS: squared dissimilarities exceed finite range");
}

int main(void) {
  rectangle();
  non_euclidean();
  return check_finish();
}
