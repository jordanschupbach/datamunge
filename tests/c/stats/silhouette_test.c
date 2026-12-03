/* C tests for datamunge/stats/silhouette.h. */
#include <datamunge/stats/silhouette.h>

#include "../check.h"

int main(void) {
  const double d[] = {0, 1, 4, 1, 0, 3, 4, 3, 0};
  const size_t labels[] = {2, 2, 8};
  datamunge_stats_SilhouetteResult r;
  CHECK_OK(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(d, 3, 3), labels, 3, &r));
  CHECK(r.observation_count == 3 && r.cluster_count == 2);
  CHECK(r.observations[0].cluster == 2 && r.observations[0].neighbor == 8);
  CHECK_NEAR(r.observations[0].within_mean, 1.0, 0);
  CHECK_NEAR(r.observations[0].neighbor_mean, 4.0, 0);
  CHECK_NEAR(r.observations[0].width, 0.75, 1e-15);
  CHECK_NEAR(r.observations[1].width, 2.0 / 3.0, 1e-15);
  /* A singleton has width zero; its neighbour mean is the average distance to the other cluster. */
  CHECK(r.observations[2].cluster == 8 && r.observations[2].neighbor == 2);
  CHECK(r.observations[2].width == 0 && r.observations[2].within_mean == 0);
  CHECK_NEAR(r.observations[2].neighbor_mean, 3.5, 0);
  CHECK(r.clusters[0].label == 2 && r.clusters[0].count == 2);
  CHECK_NEAR(r.clusters[0].mean_width, (0.75 + 2.0 / 3.0) / 2, 1e-15);
  CHECK(r.clusters[1].label == 8 && r.clusters[1].count == 1 && r.clusters[1].mean_width == 0);
  CHECK_NEAR(r.mean_width, (0.75 + 2.0 / 3.0) / 3, 1e-15);
  datamunge_stats_SilhouetteResult_free(&r);
  CHECK(r.observations == NULL && r.clusters == NULL);
  datamunge_stats_SilhouetteResult_free(NULL);

  /* Errors. */
  const size_t same[] = {1, 1, 1};
  CHECK_STATUS(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(d, 3, 3), same, 3, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "silhouette analysis: at least two clusters are required");
  CHECK_STATUS(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(d, 3, 3), labels, 2, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "silhouette analysis: nonempty dissimilarity matrix and row labels must agree");
  const double diag[] = {0, 1, 1, 1};
  const size_t two[] = {0, 1};
  CHECK_STATUS(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(diag, 2, 2), two, 2, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "silhouette analysis: dissimilarity diagonal must be zero");
  const double asym[] = {0, 1, 2, 0};
  CHECK_STATUS(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(asym, 2, 2), two, 2, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "silhouette analysis: dissimilarities must be nonnegative, finite and symmetric");
  CHECK(r.observations == NULL);
  return check_finish();
}
