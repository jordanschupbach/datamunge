/* C tests of datamunge/stats/lm_marginal_means.h. */
#include "../check.h"

#include <datamunge/random/distributions.h>
#include <datamunge/stats/lm_marginal_means.h>

#include <math.h>

int main(void) {
  /* Model y = b0 + b1 x with identity covariance; grid rows (1, 0), (1, 2), (1, 4). */
  const double x[6] = {1, 0, 1, 2, 1, 4};
  const double beta[2] = {1, 0.5};
  const double cov[4] = {1, 0, 0, 1};
  const size_t pooled[3] = {0, 0, 0}, split[3] = {0, 1, 1};
  datamunge_stats_MarginalEstimate means[2], contrasts[1];
  double mcov[4], ccov[1], q;

  /* Pooled mean row (1, 2): estimate 2, variance 1 + 4 = 5. */
  CHECK_OK(datamunge_stats_lm_marginal_means(x, 3, 2, pooled, 1, NULL, NULL, 0, 0, beta, cov, 10, 0.95, 1, means, mcov,
                                             contrasts, ccov));
  CHECK_NEAR(means[0].estimate, 2, 1e-15);
  CHECK_NEAR(means[0].standard_error, sqrt(5.0), 1e-15);
  CHECK_NEAR(mcov[0], 5, 1e-15);
  CHECK_OK(datamunge_random_student_t_quantile(0.025, 10, &q));
  CHECK_NEAR(means[0].lower, 2 + q * sqrt(5.0), 1e-13);
  CHECK_NEAR(means[0].upper, 2 - q * sqrt(5.0), 1e-13);

  /* Two groups, weights normalized by the group maximum; contrast group1 - group0. */
  {
    const double w[3] = {2, 1, 3};
    const double c[2] = {-1, 1};
    CHECK_OK(datamunge_stats_lm_marginal_means(x, 3, 2, split, 2, w, c, 1, 2, beta, cov, 10, 0.9, 0, means, mcov,
                                               contrasts, ccov));
    CHECK_NEAR(means[0].estimate, 1, 1e-15);
    /* Group 1 rows x = 2 (w 1/3) and x = 4 (w 1): mean x = (2/3 + 4) / (4/3) = 3.5. */
    CHECK_NEAR(means[1].estimate, 1 + 0.5 * 3.5, 1e-15);
    CHECK_NEAR(mcov[1], 1, 1e-15);
    CHECK_NEAR(mcov[3], 1 + 3.5 * 3.5, 1e-14);
    CHECK_NEAR(contrasts[0].estimate, 1.75, 1e-15);
    CHECK_NEAR(ccov[0], 3.5 * 3.5, 1e-14);
  }

  CHECK_STATUS(datamunge_stats_lm_marginal_means(x, 0, 2, pooled, 1, NULL, NULL, 0, 0, beta, cov, 10, 0.95, 1, means,
                                                 mcov, contrasts, ccov),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: invalid grid or interval options");
  CHECK_STATUS(datamunge_stats_lm_marginal_means(x, 3, 2, pooled, 1, NULL, NULL, 0, 0, beta, cov, 10, 1, 1, means,
                                                 mcov, contrasts, ccov),
               DATAMUNGE_INVALID_ARGUMENT);
  {
    const double bad_w[3] = {1, -1, 1}, zero_w[3] = {0, 1, 1}, c3[3] = {1, 1, 1};
    CHECK_STATUS(datamunge_stats_lm_marginal_means(x, 3, 2, pooled, 1, bad_w, NULL, 0, 0, beta, cov, 10, 0.95, 1,
                                                   means, mcov, contrasts, ccov),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: invalid weight or contrast coefficient");
    CHECK_STATUS(datamunge_stats_lm_marginal_means(x, 3, 2, split, 2, zero_w, NULL, 0, 0, beta, cov, 10, 0.95, 1,
                                                   means, mcov, contrasts, ccov),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: every group needs positive total weight");
    CHECK_STATUS(datamunge_stats_lm_marginal_means(x, 3, 2, split, 2, NULL, c3, 1, 3, beta, cov, 10, 0.95, 1, means,
                                                   mcov, contrasts, ccov),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: contrast columns must match groups");
  }
  {
    const double xn[6] = {1, 0, 1, NAN, 1, 4};
    CHECK_STATUS(datamunge_stats_lm_marginal_means(xn, 3, 2, pooled, 1, NULL, NULL, 0, 0, beta, cov, 10, 0.95, 1,
                                                   means, mcov, contrasts, ccov),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: missing or nonfinite grid predictor");
  }
  {
    const double huge_cov[4] = {1e308, 0, 0, 1e308};
    const double xb[6] = {1e10, 0, 1e10, 0, 1e10, 0};
    CHECK_STATUS(datamunge_stats_lm_marginal_means(xb, 3, 2, pooled, 1, NULL, NULL, 0, 0, beta, huge_cov, 10, 0.95, 1,
                                                   means, mcov, contrasts, ccov),
                 DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "LM::estimated_marginal_means: result exceeds finite double range");
  }
  return check_finish();
}
