/** @file clustering_diagnostics_test.c
 *  @brief Checks clustering scores, ordered class names, and native figure geometry.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/clustering_diagnostics.h>
#include <limits.h>

#include "../check.h"

/** @brief Checks adjusted Rand and purity with sparse assignments and noise. */
static void test_agreement(void) {
  const datamunge_text truth[] = {{"a", 1}, {"a", 1}, {"b", 1}, {"b", 1}};
  const int labels[] = {8, INT_MAX, 8, INT_MAX};
  datamunge_stats_ClusterAgreement score = {0};
  CHECK_OK(datamunge_stats_cluster_agreement(labels, 4, truth, 4, &score));
  CHECK(score.observations == 4 && score.clusters == 2 && score.noise == 0);
  CHECK(score.purity == 0.5 && score.adjusted_rand == -0.5 && score.coverage == 1);
  const int half_noise[] = {8, 8, -1, -1};
  CHECK_OK(datamunge_stats_cluster_agreement(half_noise, 4, truth, 4, &score));
  CHECK(score.clusters == 1 && score.noise == 2);
  CHECK(score.purity == 1 && score.coverage == .5 && score.adjusted_rand == 1);
  const int noise[] = {-1, -1, -1, -1};
  CHECK_OK(datamunge_stats_cluster_agreement(noise, 4, truth, 4, &score));
  CHECK(score.clusters == 0 && score.noise == 4);
  CHECK(isnan(score.purity) && !signbit(score.purity) && score.coverage == 0 && score.adjusted_rand == 0);
  const int invalid[] = {1, -2, 3, 4};
  CHECK_STATUS(datamunge_stats_cluster_agreement(invalid, 4, truth, 4, &score), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clustering diagnostics: label below -1");
  CHECK_STATUS(datamunge_stats_cluster_agreement(invalid, 2, truth, 4, &score), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(score.noise == 4);
}

/** @brief Checks ordering and majority ties for binary and empty class names. */
static void test_composition(void) {
  const int labels[] = {42, 42, 2, -1, 2};
  const datamunge_text truth[] = {{"a\0b", 3}, {"a", 1}, {NULL, 0}, {"a\0z", 3}, {"a\0z", 3}};
  datamunge_stats_ClusterCompositionRow* rows = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_cluster_composition(labels, 5, truth, 5, &rows, &count));
  CHECK(count == 3 && rows);
  if (count == 3) {
    CHECK(rows[0].cluster == -1 && rows[0].size == 1 && rows[0].purity == 1);
    CHECK(rows[0].majority_class.size == 3 && !memcmp(rows[0].majority_class.data, "a\0z", 3));
    CHECK(rows[1].cluster == 2 && rows[1].majority_class.size == 0 && rows[1].majority_count == 1);
    CHECK(rows[2].cluster == 42 && rows[2].size == 2 && rows[2].purity == .5);
    CHECK(rows[2].majority_class.size == 1 && rows[2].majority_class.data[0] == 'a');
  }
  datamunge_free(rows);
}

/** @brief Exercises table growth when most rows describe different classes and clusters. */
static void test_sparse_table(void) {
  int labels[130];
  char names[130][8];
  datamunge_text truth[130];
  for (size_t i = 0; i < 130; ++i) {
    labels[i] = (int)i * 97;
    datamunge_text_snprintf(names[i], sizeof(names[i]), "c%zu", i);
    truth[i] = datamunge_text_of(names[i]);
  }
  datamunge_stats_ClusterAgreement score = {0};
  CHECK_OK(datamunge_stats_cluster_agreement(labels, 130, truth, 130, &score));
  CHECK(score.clusters == 130 && score.adjusted_rand == 1 && score.purity == 1);
  datamunge_stats_ClusterCompositionRow* rows = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_cluster_composition(labels, 130, truth, 130, &rows, &count));
  CHECK(count == 130);
  if (count == 130) {
    for (size_t i = 0; i < count; ++i) {
      CHECK(rows[i].cluster == labels[i] && rows[i].size == 1);
      CHECK(rows[i].majority_class.data == names[i] && rows[i].majority_count == 1);
    }
  }
  datamunge_free(rows);
}

/** @brief Checks projection series, stride handling, and precedence of row validation. */
static void test_projection(void) {
  const double x[] = {3, 7, 1, 7, -1}, y[] = {2, 2, 2};
  int labels[] = {11, -1, 11};
  uint8_t valid[] = {1, 1, 1};
  const datamunge_stats_ClusterProjection p = {
      {x + 4, 3, -2}, {y, 3, 1}, {valid, 3, 1}, {0}, labels, 3};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_cluster_projection(&builder, &p, datamunge_text_of("Projection"),
      datamunge_text_of("x"), datamunge_text_of("y")));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.settings->has_x_limits && view.settings->has_y_limits);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) {
    CHECK_STR(view.series[0].label.data, "noise");
    CHECK_STR(view.series[1].label.data, "cluster 11");
    CHECK(view.series[1].nx == 2 && view.series[1].x[0] == -1 && view.series[1].x[1] == 3);
    CHECK(view.series[1].color.b == 235);
  }
  valid[0] = 0;
  labels[1] = -2;
  const datamunge_text empty = {0};
  CHECK_STATUS(datamunge_stats_plot_cluster_projection(&builder, &p, empty, empty, empty), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_clusters: null coordinate");
  labels[0] = -2;
  CHECK_STATUS(datamunge_stats_plot_cluster_projection(&builder, &p, empty, empty, empty), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_clusters: label below -1");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks nontrivial leaf order, merge heights and rejection of malformed histories. */
static void test_dendrogram(void) {
  datamunge_stats_AgglomerativeClustering_Merge merges[] = {{3, 1, 1, 2}, {0, 2, 2, 2}, {5, 4, 4, 4}};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const datamunge_text title = datamunge_text_of("Tree");
  CHECK_OK(datamunge_stats_plot_dendrogram(&builder, 4, merges, 3, title));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.title.data, "Tree");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) {
    CHECK(view.series[0].x[0] == 2 && view.series[0].x[3] == 3);
    CHECK(view.series[1].x[0] == 0 && view.series[1].x[3] == 1);
    CHECK(view.series[2].x[0] == .5 && view.series[2].x[3] == 2.5);
    CHECK(view.series[2].y[0] == 2 && view.series[2].y[1] == 4 && view.series[2].y[3] == 1);
  }
  CHECK_STATUS(datamunge_stats_plot_dendrogram(&builder, 4, merges, 2, title), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_dendrogram: incomplete fitted tree");
  merges[2].cluster_b = 1;
  CHECK_STATUS(datamunge_stats_plot_dendrogram(&builder, 4, merges, 3, title), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_dendrogram: invalid tree geometry");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Runs the native clustering diagnostics tests. */
int main(void) {
  test_agreement();
  test_composition();
  test_sparse_table();
  test_projection();
  test_dendrogram();
  return check_finish();
}
