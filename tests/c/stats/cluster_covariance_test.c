/* C tests for datamunge/stats/cluster_covariance.h. */
#include <datamunge/stats/cluster_covariance.h>

#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* Two rows per cluster, one coefficient: cluster totals 3 and -1 give 9 + 1 = 10. */
  const long double scores[4] = {1, 2, -2, 1};
  const int64_t a[4] = {5, 5, 1, 1}, b[4] = {0, 1, 0, 1};
  const int64_t* one[1] = {a};
  const int64_t* two[2] = {a, b};
  const int64_t* many[64];
  datamunge_stats_ClusterCovarianceResult r;
  size_t i;
  CHECK_OK(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, one, 1, 3, 0, &r));
  CHECK(r.rank == 1 && r.ncomponents == 1);
  CHECK_NEAR(r.covariance[0], 10.0, 1e-15);
  CHECK(r.components[0].ngroups == 2 && r.components[0].groups[0].labels[0] == 1 &&
        r.components[0].groups[1].labels[0] == 5 && r.components[0].groups[0].observations == 2);
  CHECK(r.components[0].multiplier == 1);
  datamunge_stats_ClusterCovarianceResult_free(&r);
  CHECK(r.components == NULL && r.covariance == NULL);

  /* Finite-sample factor G/(G-1) (n-1)/df = 2 * 3/3. */
  CHECK_OK(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, one, 1, 3, 1, &r));
  CHECK_NEAR(r.covariance[0], 20.0, 1e-15);
  datamunge_stats_ClusterCovarianceResult_free(&r);

  /* Two-way: A (10) + B (totals -1, 3: 10) - A x B (each row alone: 1 + 4 + 4 + 1 = 10) = 10. */
  CHECK_OK(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, two, 2, 3, 0, &r));
  CHECK(r.ncomponents == 3 && r.components[2].ndimensions == 2 && r.components[2].multiplier == -1);
  CHECK_NEAR(r.covariance[0], 10.0, 1e-15);
  CHECK(r.components[2].ngroups == 4 && r.components[2].groups[0].labels[0] == 1 &&
        r.components[2].groups[0].labels[1] == 0);
  datamunge_stats_ClusterCovarianceResult_free(&r);

  CHECK_STATUS(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, one, 0, 3, 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM cluster covariance: specify at least one clustering dimension");
  for (i = 0; i < 64; ++i) many[i] = a;
  CHECK_STATUS(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, many, 64, 3, 0, &r),
               DATAMUNGE_LENGTH_ERROR);
  {
    const int64_t same[4] = {0, 0, 0, 0};
    const int64_t* s1[1] = {same};
    CHECK_STATUS(datamunge_stats_cluster_covariance_from_scores(scores, 4, 1, s1, 1, 3, 1, &r),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "LM cluster covariance: adjusted components need at least two groups");
  }
  {
    const long double huge[2] = {1e200L, 1e200L};
    CHECK_STATUS(datamunge_stats_cluster_covariance_from_scores(huge, 2, 1, one, 1, 1, 0, &r), DATAMUNGE_OVERFLOW);
  }
  return check_finish();
}
