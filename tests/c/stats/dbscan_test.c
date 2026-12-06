/** @file dbscan_test.c
 *  @brief Exercises metric thresholds, border ownership and validation in native DBSCAN.
 */
#include <datamunge/stats/dbscan.h>

#include "../check.h"

/** @brief Verifies a noise point can join a cluster and shared borders go to the first cluster. */
static void test_border(void) {
  const double x[] = {1, 0, -0.5, -0.5, -0.5, 2, 2.5, 2.5, 2.5, 10};
  const int expected[] = {0, 0, 0, 0, 0, 1, 1, 1, 1, -1};
  int labels[10];
  const datamunge_stats_DBSCANOptions options = {1, 4, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_DBSCANFit fit;
  CHECK_OK(datamunge_stats_fit_dbscan(datamunge_cmat_f64_of(x, 10, 1), options, labels, 10, &fit));
  CHECK(fit.n_clusters == 2 && fit.n_noise == 1);
  for (size_t i = 0; i < 10; ++i) CHECK(labels[i] == expected[i]);
}

/** @brief Uses a strided matrix and a pair exactly on the Euclidean radius. */
static void test_metrics(void) {
  const double x[] = {3, 9, 4, 9, 0, 9, 0, 9, 40, 9, 40};
  const datamunge_cmat_f64 points = {x + 8, 3, 2, -4, 2};
  datamunge_stats_DBSCANOptions options = {5, 2, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_DBSCANFit fit;
  int labels[3];
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 3, &fit));
  CHECK(fit.n_clusters == 1 && fit.n_noise == 1);
  CHECK(labels[0] == -1 && labels[1] == 0 && labels[2] == 0);
  options.eps = nextafter(5, 0);
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 3, &fit));
  CHECK(fit.n_clusters == 0 && fit.n_noise == 3);
  options.eps = 5;
  options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 3, &fit));
  CHECK(fit.n_clusters == 0 && fit.n_noise == 3);
  options.eps = 7;
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 3, &fit));
  CHECK(fit.n_clusters == 1 && fit.n_noise == 1);
}

/** @brief Covers a dense queue across the packed word boundary and nonfinite distances. */
static void test_dense_and_nonfinite(void) {
  double x[129] = {0};
  int labels[129];
  datamunge_stats_DBSCANOptions options = {0.5, 129, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  const datamunge_cmat_f64 points = datamunge_cmat_f64_of(x, 129, 1);
  datamunge_stats_DBSCANFit fit;
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 129, &fit));
  CHECK(fit.n_clusters == 1 && fit.n_noise == 0);
  for (size_t i = 0; i < 129; ++i) CHECK(labels[i] == 0);
  options.min_samples = 130;
  CHECK_OK(datamunge_stats_fit_dbscan(points, options, labels, 129, &fit));
  CHECK(fit.n_clusters == 0 && fit.n_noise == 129);
  x[1] = INFINITY;
  x[2] = INFINITY;
  options.eps = INFINITY;
  options.min_samples = 3;
  CHECK_OK(datamunge_stats_fit_dbscan(datamunge_cmat_f64_of(x, 3, 1), options, labels, 129, &fit));
  CHECK(fit.n_clusters == 1 && fit.n_noise == 0);
  options.eps = NAN;
  options.min_samples = 1;
  CHECK_OK(datamunge_stats_fit_dbscan(datamunge_cmat_f64_of(x, 3, 1), options, labels, 129, &fit));
  CHECK(fit.n_clusters == 3 && fit.n_noise == 0);
  CHECK(labels[0] == 0 && labels[1] == 1 && labels[2] == 2);
}

/** @brief Checks errors are reported before changing the outputs. */
static void test_invalid(void) {
  datamunge_stats_DBSCANOptions options = {0, 0, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  datamunge_stats_DBSCANFit fit = {37, 41};
  const double x = 0;
  int label = 15;
  const datamunge_cmat_f64 points = datamunge_cmat_f64_of(&x, 1, 1);
  CHECK_STATUS(datamunge_stats_DBSCANOptions_validate(options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DBSCAN: eps must be positive");
  options.eps = 1;
  CHECK_STATUS(datamunge_stats_DBSCANOptions_validate(options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DBSCAN: min_samples must be at least 1");
  options.min_samples = 1;
  const datamunge_cmat_f64 empty = datamunge_cmat_f64_of(NULL, 0, 1);
  CHECK_STATUS(datamunge_stats_fit_dbscan(empty, options, &label, 1, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DBSCAN: no complete observations to fit");
  CHECK_STATUS(datamunge_stats_fit_dbscan(points, options, &label, 0, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(label == 15 && fit.n_clusters == 37 && fit.n_noise == 41);
}

/** @brief Runs the native DBSCAN tests. */
int main(void) {
  test_border();
  test_metrics();
  test_dense_and_nonfinite();
  test_invalid();
  return check_finish();
}
