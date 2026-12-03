/** @file hdbscan_test.c
 *  @brief C tests for HDBSCAN clustering (hdbscan.h). */
#include <datamunge/stats/hdbscan.h>

#include "../check.h"

int main(void) {
  /* Two well separated groups of four points on a line. */
  const double x[8] = {0, 0.1, 0.2, 0.3, 10, 10.1, 10.2, 10.3};
  const datamunge_stats_HdbscanOptions o = {3, 0, 0};
  datamunge_stats_HdbscanFit fit;
  CHECK_OK(datamunge_stats_fit_hdbscan(datamunge_cmat_f64_of(x, 8, 1), &o, &fit));
  CHECK(fit.n == 8 && fit.mst_count == 7);
  for (int i = 1; i < 4; ++i) CHECK(fit.labels[i] == fit.labels[0]);
  for (int i = 5; i < 8; ++i) CHECK(fit.labels[i] == fit.labels[4]);
  CHECK(fit.labels[0] >= 0 && fit.labels[4] >= 0 && fit.labels[0] != fit.labels[4]);
  /* Core distance with min_samples = 3 (self included) of an end point is 0.2. */
  CHECK_NEAR(fit.core_distances[0], 0.2, 1e-15);
  CHECK_NEAR(fit.minimum_spanning_tree[6].distance, 9.7, 1e-12);
  for (size_t i = 1; i < fit.mst_count; ++i)
    CHECK(fit.minimum_spanning_tree[i - 1].distance <= fit.minimum_spanning_tree[i].distance);
  CHECK(fit.cluster_count == 3 && fit.clusters[0].id == 8 && !fit.clusters[0].selected);
  CHECK(fit.clusters[1].selected && fit.clusters[2].selected);
  datamunge_stats_HdbscanFit_clear(&fit);
  CHECK(fit.labels == NULL);

  const datamunge_stats_HdbscanOptions bad = {1, 0, 0};
  CHECK_STATUS(datamunge_stats_fit_hdbscan(datamunge_cmat_f64_of(x, 8, 1), &bad, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HDBSCAN: invalid dimensions, controls or observations");
  const double huge[2] = {-1.5e308, 1.5e308};
  const datamunge_stats_HdbscanOptions two = {2, 2, 0};
  CHECK_STATUS(datamunge_stats_fit_hdbscan(datamunge_cmat_f64_of(huge, 2, 1), &two, &fit), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "HDBSCAN: Euclidean distance exceeds finite double range");
  return check_finish();
}
