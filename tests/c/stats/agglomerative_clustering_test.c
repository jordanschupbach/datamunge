/** @file agglomerative_clustering_test.c
 *  @brief Exercises agglomerative fit, deterministic merge ties and native tree cuts.
 */
#include <datamunge/stats/agglomerative_clustering.h>

#include "../check.h"

/** @brief Checks Ward heights, fitted labels, cut labels and the stored tree's IDs. */
static void test_ward(void) {
  const double x[] = {0, 2, 8, 10};
  const datamunge_stats_AgglomerativeClusteringOptions options = {
      2, DATAMUNGE_STATS_LINKAGE_WARD, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_AgglomerativeClustering_Merge merges[3];
  size_t labels[] = {91, 91, 91, 91, 91, 91, 91, 91};
  const datamunge_vec_sz out = {labels, 4, 2};
  CHECK_OK(datamunge_stats_AgglomerativeClusteringOptions_validate(options));
  CHECK_OK(datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64_of(x, 4, 1), options, merges, 3, out));
  CHECK(merges[0].cluster_a == 0 && merges[0].cluster_b == 1 && merges[0].size == 2 && merges[0].distance == 2);
  CHECK(merges[1].cluster_a == 2 && merges[1].cluster_b == 3 && merges[1].size == 2 && merges[1].distance == 2);
  CHECK(merges[2].cluster_a == 4 && merges[2].cluster_b == 5 && merges[2].size == 4);
  CHECK_NEAR(merges[2].distance, sqrt(128), 1e-12);
  CHECK(labels[0] == 0 && labels[2] == 0 && labels[4] == 1 && labels[6] == 1);
  CHECK(labels[1] == 91 && labels[3] == 91 && labels[5] == 91 && labels[7] == 91);
  CHECK_OK(datamunge_stats_AgglomerativeClustering_cut(merges, 1, 4, 3, out));
  CHECK(labels[0] == 0 && labels[2] == 0 && labels[4] == 1 && labels[6] == 2);
  CHECK_OK(datamunge_stats_AgglomerativeClustering_cut(merges, 3, 4, 1, out));
  CHECK(labels[0] == 0 && labels[2] == 0 && labels[4] == 0 && labels[6] == 0);
  CHECK_OK(datamunge_stats_AgglomerativeClustering_cut(NULL, 0, 4, 4, out));
  CHECK(labels[0] == 0 && labels[2] == 1 && labels[4] == 2 && labels[6] == 3);
  CHECK_STR(datamunge_stats_LinkageCriterion_name(options.linkage), "ward");
}

/** @brief Checks linkage updates for a negatively strided Manhattan matrix. */
static void test_manhattan(void) {
  const double x[] = {10, 99, 10, 99, 1, 99, 1, 99, 0, 99, 0};
  const datamunge_cmat_f64 points = {x + 8, 3, 2, -4, 2};
  const double final_heights[] = {18, 20, 19};
  const datamunge_stats_LinkageCriterion linkages[] = {
      DATAMUNGE_STATS_LINKAGE_SINGLE, DATAMUNGE_STATS_LINKAGE_COMPLETE, DATAMUNGE_STATS_LINKAGE_AVERAGE};
  size_t labels[3];
  for (size_t i = 0; i < 3; ++i) {
    const datamunge_stats_AgglomerativeClusteringOptions options = {2, linkages[i], DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN};
    datamunge_stats_AgglomerativeClustering_Merge merges[2];
    CHECK_OK(datamunge_stats_fit_agglomerative_clustering(points, options, merges, 2, datamunge_vec_sz_of(labels, 3)));
    CHECK(merges[0].cluster_a == 0 && merges[0].cluster_b == 1 && merges[0].distance == 2);
    CHECK(merges[1].cluster_a == 2 && merges[1].cluster_b == 3 && merges[1].distance == final_heights[i]);
    CHECK(labels[0] == 0 && labels[1] == 0 && labels[2] == 1);
  }
}

/** @brief Verifies tied pairs use logical IDs even when matrix rows are reused. */
static void test_ties(void) {
  const double x[] = {0, 1, 2, 3, 4, 5};
  const datamunge_stats_AgglomerativeClusteringOptions options = {
      3, DATAMUNGE_STATS_LINKAGE_SINGLE, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_AgglomerativeClustering_Merge merges[5];
  size_t labels[6];
  CHECK_OK(datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64_of(x, 6, 1),
      options, merges, 5, datamunge_vec_sz_of(labels, 6)));
  const size_t expected_a[] = {0, 2, 4, 6, 8}, expected_b[] = {1, 3, 5, 7, 9};
  for (size_t i = 0; i < 5; ++i) {
    CHECK(merges[i].cluster_a == expected_a[i] && merges[i].cluster_b == expected_b[i]);
    CHECK(merges[i].distance == 1);
  }
  for (size_t i = 0; i < 6; ++i) CHECK(labels[i] == i / 2);
}

/** @brief Checks malformed histories and dimensions before relying on their shapes. */
static void test_invalid(void) {
  const double x[] = {0, 1, INFINITY};
  size_t labels[3] = {37, 37, 37};
  const datamunge_vec_sz out = datamunge_vec_sz_of(labels, 3);
  const datamunge_cmat_f64 points = datamunge_cmat_f64_of(x, 3, 1);
  datamunge_stats_AgglomerativeClusteringOptions options = {
      2, DATAMUNGE_STATS_LINKAGE_WARD, DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN};
  datamunge_stats_AgglomerativeClustering_Merge merges[2];
  CHECK_STATUS(datamunge_stats_AgglomerativeClusteringOptions_validate(options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AgglomerativeClustering: ward linkage requires Euclidean distance");
  options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN;
  CHECK_STATUS(datamunge_stats_fit_agglomerative_clustering(points, options, merges, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AgglomerativeClustering: no eligible merge distance");
  CHECK(labels[0] == 37 && labels[1] == 37 && labels[2] == 37);
  merges[0] = (datamunge_stats_AgglomerativeClustering_Merge){0, 1, 1, 2};
  merges[1] = (datamunge_stats_AgglomerativeClustering_Merge){1, 2, 2, 2};
  CHECK_STATUS(datamunge_stats_AgglomerativeClustering_cut(merges, 2, 3, 1, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AgglomerativeClustering::cut: invalid merge history");
  CHECK_STATUS(datamunge_stats_AgglomerativeClustering_cut(merges, 1, 3, 0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AgglomerativeClustering::cut: n_clusters out of range");
}

/** @brief Runs all native agglomerative clustering tests. */
int main(void) {
  test_ward();
  test_manhattan();
  test_ties();
  test_invalid();
  return check_finish();
}
