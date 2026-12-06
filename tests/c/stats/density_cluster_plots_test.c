/** @file density_cluster_plots_test.c
 *  @brief Exercises native density diagnostics, plot layers and invalid hierarchies.
 */
#include <datamunge/stats/density_cluster_plots.h>
#include "../check.h"

/** @brief Checks nearest distances and Euclidean roles on strided input. */
static void test_distances(void) {
  const double x[] = {10, 9, 3, 9, 1, 9, 0};
  const datamunge_cmat_f64 points = {x + 6, 4, 1, -2, 1};
  double distance[] = {0, 9, 0, 9, 0, 9, 0};
  const datamunge_vec_f64 out = {distance, 4, 2};
  CHECK_OK(datamunge_stats_k_distances(points, 1, out));
  CHECK(distance[0] == 1 && distance[2] == 1 && distance[4] == 2 && distance[6] == 7);
  CHECK(distance[1] == 9 && distance[3] == 9 && distance[5] == 9);
  CHECK_OK(datamunge_stats_k_distances(points, 3, out));
  CHECK(distance[0] == 10 && distance[2] == 9 && distance[4] == 7 && distance[6] == 10);
  CHECK_STATUS(datamunge_stats_k_distances(points, 4, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "k_distances: k must be between 1 and rows - 1");

  const double y[] = {0, 0.1, 0.2, 2};
  const datamunge_cmat_f64 rows = datamunge_cmat_f64_of(y, 4, 1);
  datamunge_stats_DensityPointType types[4];
  CHECK_OK(datamunge_stats_dbscan_point_types(rows, .15, 3, types));
  CHECK(types[0] == DATAMUNGE_STATS_DENSITY_BORDER && types[1] == DATAMUNGE_STATS_DENSITY_CORE);
  CHECK(types[2] == DATAMUNGE_STATS_DENSITY_BORDER && types[3] == DATAMUNGE_STATS_DENSITY_NOISE);
  CHECK_STATUS(datamunge_stats_dbscan_point_types(rows, NAN, 3, types), DATAMUNGE_INVALID_ARGUMENT);
  const double z[] = {0, 1, NAN};
  CHECK_OK(datamunge_stats_k_distances(datamunge_cmat_f64_of(z, 3, 1), 1, out));
  CHECK(distance[0] == 1 && distance[2] == 1 && isnan(distance[4]));
}

/** @brief Checks the reported radius, knee, circles and label validation. */
static void test_dbscan_plots(void) {
  const double x[] = {0, 0.1, 0.2, 0.3, 5}, eps = .15;
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_k_distance(&builder, datamunge_cmat_f64_of(x, 5, 1), 1, &eps));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "knee at 0.1 (rank 4 of 5)");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) CHECK_STR(view.series[2].label.data, "eps = 0.15: 4 of 5 core");
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  const double y[] = {0, 0, 0, 0};
  int labels[] = {0, 0, 0, -1};
  const datamunge_stats_DensityPointType types[] = {DATAMUNGE_STATS_DENSITY_BORDER, DATAMUNGE_STATS_DENSITY_CORE,
      DATAMUNGE_STATS_DENSITY_BORDER, DATAMUNGE_STATS_DENSITY_NOISE};
  const datamunge_stats_DensityPlotSample sample = {datamunge_cvec_f64_of(x, 4), datamunge_cvec_f64_of(y, 4), labels, 4, types, 4};
  builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_dbscan_point_types(&builder, &sample, eps, 3, datamunge_text_of("x"), datamunge_text_of("y")));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "eps 0.15, min_samples 3: 1 core, 2 border, 1 noise; 1 cluster");
  CHECK(view.settings->aspect == 1 && view.n_series == 7);
  if (view.n_series == 7) CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_LINE);
  labels[3] = 5;
  CHECK_STATUS(datamunge_stats_plot_dbscan_point_types(&builder, &sample, eps, 3, datamunge_text_of("x"), datamunge_text_of("y")),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks walk order, figure geometry and malformed hierarchies. */
static void test_hdbscan_plots(void) {
  const double x[] = {0, .1, .2, .3, 5, 5.1, 5.2, 5.3};
  const datamunge_stats_HdbscanOptions options = {3, 0, 0};
  datamunge_stats_HdbscanFit fit = {0};
  CHECK_OK(datamunge_stats_fit_hdbscan(datamunge_cmat_f64_of(x, 8, 1), &options, &fit));
  if (fit.n != 8) {
    datamunge_stats_HdbscanFit_clear(&fit);
    CHECK(0);
    return;
  }
  size_t indices[8] = {0};
  double weights[8] = {0};
  const datamunge_stats_MstReachability walk = {datamunge_vec_sz_of(indices, 8), datamunge_vec_f64_of(weights, 8)};
  CHECK_OK(datamunge_stats_mst_reachability(&fit, walk));
  for (size_t i = 0; i < 8; ++i) CHECK(indices[i] == i);
  CHECK(isinf(weights[0]));
  CHECK_NEAR(weights[4], 4.7, 1e-12);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_mst_reachability(&builder, &fit));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "2 clusters, 0 noise; tallest bar 4.7");
  CHECK(view.n_series == 3);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_condensed_tree(&builder, &fit));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_CONTAINS(view.subtitle.data, "2 of 3 condensed clusters selected; stability ");
  CHECK(view.settings->has_x_limits && view.settings->has_y_limits && !view.settings->show_grid);
  size_t polys = 0;
  for (size_t i = 0; i < view.n_series; ++i) polys += view.series[i].kind == DATAMUNGE_PLOT_KIND_POLYGON;
  CHECK(polys == 5);
  const size_t endpoint = fit.minimum_spanning_tree[0].second;
  fit.minimum_spanning_tree[0].second = fit.n;
  CHECK_STATUS(datamunge_stats_mst_reachability(&fit, walk), DATAMUNGE_INVALID_ARGUMENT);
  fit.minimum_spanning_tree[0].second = endpoint;
  datamunge_stats_HdbscanFit_clear(&fit);

  datamunge_stats_HdbscanCluster cluster = {100, 1, 0, 0, 0};
  datamunge_stats_HdbscanCondensedEdge cyclic = {100, 100, 1, 1};
  fit.n = 1;
  fit.clusters = &cluster;
  fit.cluster_count = 1;
  fit.condensed_tree = &cyclic;
  fit.condensed_count = 1;
  CHECK_STATUS(datamunge_stats_plot_condensed_tree(&builder, &fit), DATAMUNGE_INVALID_ARGUMENT);
  cyclic.child = 101;
  CHECK_STATUS(datamunge_stats_plot_condensed_tree(&builder, &fit), DATAMUNGE_OUT_OF_RANGE);
  fit.condensed_count = 0;
  cluster.birth_lambda = 1e-13L;
  CHECK_OK(datamunge_stats_plot_condensed_tree(&builder, &fit));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_y_tick_labels > 8);
  datamunge_plot_RPlot_free(plot);
}

/** @brief Runs all native density diagnostics tests. */
int main(void) {
  test_distances();
  test_dbscan_plots();
  test_hdbscan_plots();
  return check_finish();
}
