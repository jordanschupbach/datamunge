/* C tests of datamunge/stats/lm_covariance.h. */
#include "../check.h"

#include <datamunge/stats/lm_covariance.h>

#include <math.h>
#include <stdint.h>

int main(void) {
  /* Intercept-only model: X = 1, (X'X)^-1 = 1/n, leverage 1/n. */
  const double ones[4] = {1, 1, 1, 1};
  const double xtx[1] = {0.25};
  const double r[4] = {1, -2, 3, -2};
  datamunge_stats_LmDesign d = {4, 1, ones, NULL, NULL, NULL};
  double cov[1];
  long double scores[4];
  const double ss = 1 + 4 + 9 + 4;

  CHECK_OK(datamunge_stats_lm_sandwich_scores(&d, xtx, r, NULL, DATAMUNGE_STATS_HC_COVARIANCE_HC0, scores));
  CHECK_NEAR((double)scores[2], 0.75, 1e-15);
  CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, NULL, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC0, cov));
  CHECK_NEAR(cov[0], ss / 16, 1e-15);
  CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, NULL, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC1, cov));
  CHECK_NEAR(cov[0], ss / 16 * 4 / 3, 1e-15);
  CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, NULL, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC2, cov));
  CHECK_NEAR(cov[0], ss / 16 / 0.75, 1e-15);
  CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, NULL, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC3, cov));
  CHECK_NEAR(cov[0], ss / 16 / 0.5625, 1e-15);
  CHECK_STATUS(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, NULL, 3, (datamunge_stats_HcCovariance)9, cov),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM covariance: unrecognized HC estimator");

  /* Weights scale each score by sqrt(w). */
  {
    const double w[4] = {4, 1, 1, 1};
    CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, r, w, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC0, cov));
    CHECK_NEAR(cov[0], (4 + 4 + 9 + 4) / 16.0, 1e-15);
  }

  /* Newey-West, lag 1: sum s_i^2 + 2 (1/2) sum s_i s_{i-1}. */
  CHECK_OK(datamunge_stats_lm_newey_west_covariance(&d, xtx, r, NULL, 3, 1, 0, cov));
  CHECK_NEAR(cov[0], (ss + (1 * -2 + -2 * 3 + 3 * -2)) / 16, 1e-15);
  CHECK_OK(datamunge_stats_lm_newey_west_covariance(&d, xtx, r, NULL, 3, 0, 1, cov));
  CHECK_NEAR(cov[0], ss / 16 * 4 / 3, 1e-15);
  CHECK_STATUS(datamunge_stats_lm_newey_west_covariance(&d, xtx, r, NULL, 3, 4, 0, cov), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM Newey-West covariance: lag must be less than fitted row count");

  /* CSR design gives the same result. */
  {
    const size_t row_ptr[5] = {0, 1, 2, 3, 4}, col_idx[4] = {0, 0, 0, 0};
    datamunge_stats_LmDesign s = {4, 1, NULL, row_ptr, col_idx, ones};
    CHECK_OK(datamunge_stats_lm_heteroscedastic_covariance(&s, xtx, r, NULL, 3, DATAMUNGE_STATS_HC_COVARIANCE_HC3, cov));
    CHECK_NEAR(cov[0], ss / 16 / 0.5625, 1e-15);
  }

  /* Leverage one: a single observation. */
  {
    const double one[1] = {1}, inv[1] = {1}, res[1] = {2};
    datamunge_stats_LmDesign single = {1, 1, one, NULL, NULL, NULL};
    CHECK_STATUS(datamunge_stats_lm_heteroscedastic_covariance(&single, inv, res, NULL, 0,
                                                               DATAMUNGE_STATS_HC_COVARIANCE_HC2, cov),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "LM covariance: leverage equals one to working precision");
  }

  /* Overflow of the narrowed entry. */
  {
    const double big[4] = {1e300, 1e300, 1e300, 1e300};
    CHECK_STATUS(datamunge_stats_lm_heteroscedastic_covariance(&d, xtx, big, NULL, 3,
                                                               DATAMUNGE_STATS_HC_COVARIANCE_HC0, cov),
                 DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "LM covariance: entry exceeds finite double range");
  }

  /* One-way clusters {0,1} and {2,3}: (s0+s1)^2 + (s2+s3)^2 = (1/16)(1 + 1). */
  {
    const int64_t labels0[4] = {7, 7, 9, 9};
    const int64_t* labels[1] = {labels0};
    datamunge_stats_ClusterCovarianceResult cc = {0};
    CHECK_OK(datamunge_stats_lm_cluster_robust_covariance(&d, xtx, r, NULL, 3, labels, 1, 0, &cc));
    CHECK(cc.rank == 1 && cc.ncomponents == 1);
    CHECK_NEAR(cc.covariance[0], 2.0 / 16, 1e-15);
    CHECK(cc.components[0].ngroups == 2);
    datamunge_stats_ClusterCovarianceResult_free(&cc);
    CHECK_STATUS(datamunge_stats_lm_cluster_robust_covariance(&d, xtx, r, NULL, 3, labels, 0, 0, &cc),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  return check_finish();
}
