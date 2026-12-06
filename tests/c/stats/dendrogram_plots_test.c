/** @file dendrogram_plots_test.c
 *  @brief Exercises native tree metrics, oriented segments and clustered heatmaps.
 */
#include <datamunge/stats/dendrogram_plots.h>

#include "../check.h"

/** @brief Tests traversal-ordered labels, rotations and cophenetic correlation. */
static void test_tree_metrics(void) {
  const datamunge_stats_AgglomerativeClustering_Merge merges[] = {{2, 0, 1, 2}, {1, 3, 4, 3}};
  const datamunge_stats_MergeHistory tree = {merges, 2, 3};
  size_t result[] = {9, 9, 9, 9, 9};
  const datamunge_vec_sz out = {result, 3, 2};
  CHECK_OK(datamunge_stats_dendrogram_order(tree, out));
  CHECK(result[0] == 1 && result[2] == 2 && result[4] == 0 && result[1] == 9 && result[3] == 9);
  CHECK_OK(datamunge_stats_cut_tree(tree, 2, out));
  CHECK(result[0] == 1 && result[2] == 0 && result[4] == 1);
  CHECK_OK(datamunge_stats_cut_tree(tree, 3, out));
  CHECK(result[0] == 2 && result[2] == 0 && result[4] == 1);

  const size_t reference[] = {0, 2, 1};
  datamunge_stats_AgglomerativeClustering_Merge rotated[2];
  CHECK_OK(datamunge_stats_rotate_to_match(tree, datamunge_cvec_sz_of(reference, 3), rotated, 2));
  const datamunge_stats_MergeHistory other = {rotated, 2, 3};
  CHECK_OK(datamunge_stats_dendrogram_order(other, out));
  CHECK(result[0] == 0 && result[2] == 2 && result[4] == 1);
  CHECK(rotated[0].distance == 1 && rotated[1].distance == 4);
  double metric = 0;
  CHECK_OK(datamunge_stats_entanglement(tree, other, &metric));
  CHECK(metric == 1);
  CHECK_OK(datamunge_stats_entanglement(tree, tree, &metric));
  CHECK(metric == 0);

  const double positions[] = {0, 10, 1};
  CHECK_OK(datamunge_stats_cophenetic_correlation(datamunge_cmat_f64_of(positions, 3, 1), tree, &metric));
  CHECK_NEAR(metric, 0.99485, 1e-4);
  datamunge_stats_AgglomerativeClustering_Merge built[2];
  CHECK_OK(datamunge_stats_merge_history(datamunge_cmat_f64_of(positions, 3, 1),
      DATAMUNGE_STATS_LINKAGE_AVERAGE, built, 2));
  CHECK(built[0].cluster_a == 0 && built[0].cluster_b == 2 && built[0].distance == 1);
  CHECK(built[1].distance == 9.5);

  const datamunge_stats_AgglomerativeClustering_Merge duplicate[] = {{0, 1, 1, 2}, {1, 2, 2, 2}};
  CHECK_STATUS(datamunge_stats_dendrogram_order((datamunge_stats_MergeHistory){duplicate, 2, 3}, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dendrogram: invalid child id");
  CHECK_STATUS(datamunge_stats_cut_tree(tree, 4, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cut_tree: k must be between 1 and the number of leaves");
}

/** @brief Checks segment geometry with different colours and the singleton-cut caption. */
static void test_drawing(void) {
  const datamunge_stats_AgglomerativeClustering_Merge merges[] = {{2, 0, 1, 2}, {1, 3, 4, 3}};
  const datamunge_stats_MergeHistory tree = {merges, 2, 3};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const datamunge_stats_DendrogramStyle style = {DATAMUNGE_STATS_DENDROGRAM_TOP, 5, 2, {0, 0, 0, 1}, 1.2};
  const datamunge_plot_RGB colors[] = {{30, 40, 50, 1}, {50, 40, 30, .5}};
  CHECK_OK(datamunge_stats_add_dendrogram(&builder, tree, style, colors, 2));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) {
    CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && view.series[0].nx == 6);
    CHECK(view.series[0].color.r == 30 && view.series[1].color.alpha == .5);
    CHECK(view.series[0].x[0] == 1 && view.series[0].y[0] == 5);
    CHECK(view.series[0].x[1] == 1 && view.series[0].y[1] == 5.5);
    CHECK(view.series[1].y[1] == 7);
  }
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  builder = datamunge_plot_RPlot_builder(plot);
  const datamunge_text labels[] = {{"a", 1}, {"b", 1}, {"c", 1}};
  CHECK_OK(datamunge_stats_plot_dendrogram_cut(&builder, tree, 3, labels, 3, NULL));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "3 clusters at height 0.5: sizes 1, 1, 1");
  CHECK(view.n_y_tick_labels == 3);
  if (view.n_y_tick_labels == 3) CHECK_STR(view.y_tick_labels[0].data, "b");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks a true crossing after rotation and a clustered matrix with a diverging scale. */
static void test_composite_plots(void) {
  const datamunge_stats_AgglomerativeClustering_Merge a[] = {{0, 1, 1, 2}, {2, 3, 2, 2}, {4, 5, 4, 4}};
  const datamunge_stats_AgglomerativeClustering_Merge b[] = {{0, 2, 1, 2}, {1, 3, 2, 2}, {4, 5, 4, 4}};
  const datamunge_stats_TanglegramOptions opts = {NULL, 0, {"left", 4}, {"right", 5}, 2};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_tanglegram(&builder, (datamunge_stats_MergeHistory){a, 3, 4},
      (datamunge_stats_MergeHistory){b, 3, 4}, &opts));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.subtitle.data, "entanglement 0.25; 2 of 4 lines cross another");
  CHECK(view.n_series == 8 && !view.n_y_tick_labels);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  builder = datamunge_plot_RPlot_builder(plot);
  const double z[] = {1, 2, 1.1, 2.2, 5, 1}, constant[] = {1, 2, 1, 4, 1, 5};
  const datamunge_text r[] = {{"a", 1}, {"b", 1}, {"c", 1}}, c[] = {{"x", 1}, {"y", 1}};
  const datamunge_stats_ClusteredHeatmapOptions heatmap = {
      DATAMUNGE_STATS_LINKAGE_AVERAGE, true, {"Heatmap", 7}, {"z-score", 7}};
  CHECK_OK(datamunge_stats_plot_clustered_heatmap(&builder, datamunge_cmat_f64_of(z, 3, 2), r, 3, c, 2, &heatmap));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_CONTAINS(view.subtitle.data, "average linkage; row cophenetic correlation");
  CHECK(view.settings->x_min < -.5 && view.n_x_tick_labels == 2 && view.n_y_tick_labels == 3);
  CHECK_STATUS(datamunge_stats_plot_clustered_heatmap(&builder, datamunge_cmat_f64_of(constant, 3, 2), r, 3, c, 2, &heatmap),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_clustered_heatmap: constant column x");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Runs the native dendrogram tests. */
int main(void) {
  test_tree_metrics();
  test_drawing();
  test_composite_plots();
  return check_finish();
}
