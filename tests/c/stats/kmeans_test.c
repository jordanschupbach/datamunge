/** @file kmeans_test.c
 *  @brief The C k-means fit: two separated groups, null rows, determinism, prediction and errors. */
#include <datamunge/stats/kmeans.h>

#include "../check.h"

int main(void) {
  const double a[] = {0, 0.2, 0.1, 10, 10.2, 10.1, 99};
  const double b[] = {0, 0.1, 0.2, 5, 5.1, 5.2, 99};
  const uint8_t va[] = {1, 1, 1, 1, 1, 1, 1}, vb[] = {1, 1, 1, 1, 1, 1, 0};
  const double* cols[] = {a, b};
  const uint8_t* valid[] = {va, vb};
  datamunge_stats_KMeansOptions o = datamunge_stats_kmeans_defaults();
  CHECK(o.n_clusters == 8 && o.n_init == 10 && o.seed == 42);
  o.n_clusters = 2;
  datamunge_stats_KMeansResult r;
  CHECK_OK(datamunge_stats_kmeans_fit(cols, valid, 2, 7, &o, &r));
  CHECK(r.observations == 6 && r.label_count == 6 && r.center_rows == 2 && r.center_cols == 2);
  CHECK(r.labels[0] == r.labels[1] && r.labels[1] == r.labels[2]);
  CHECK(r.labels[3] == r.labels[4] && r.labels[4] == r.labels[5] && r.labels[0] != r.labels[3]);
  const size_t hi = r.labels[3];
  CHECK_NEAR(r.centers[hi * 2], 10.1, 1e-12);
  CHECK_NEAR(r.centers[hi * 2 + 1], 5.1, 1e-12);
  CHECK_NEAR(r.inertia, 4 * 0.02 + 0, 1e-12); /* each group: squared deviations 0.02 + 0.02 */

  datamunge_stats_KMeansResult r2;
  CHECK_OK(datamunge_stats_kmeans_fit(cols, valid, 2, 7, &o, &r2));
  CHECK(r2.inertia == r.inertia && r2.labels[0] == r.labels[0]);
  datamunge_stats_KMeansResult_free(&r2);

  const double pts[] = {9, 6, -1, 0};
  size_t lab[2];
  datamunge_cmat_f64 cv = {r.centers, 2, 2, 2, 1}, xv = {pts, 2, 2, 2, 1};
  CHECK_OK(datamunge_stats_kmeans_predict(cv, xv, lab));
  CHECK(lab[0] == hi && lab[1] == r.labels[0]);
  datamunge_stats_KMeansResult_free(&r);

  o.n_clusters = 7;
  CHECK_STATUS(datamunge_stats_kmeans_fit(cols, valid, 2, 7, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KMeans: fewer complete observations than n_clusters");
  o.n_clusters = 0;
  CHECK_STATUS(datamunge_stats_kmeans_fit(cols, valid, 2, 7, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_kmeans_check(0, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KMeans: feature_columns must not be empty");
  return check_finish();
}
