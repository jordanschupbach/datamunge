/* C tests for datamunge/stats/likelihood_tests.h. */
#include <datamunge/stats/likelihood_tests.h>

#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_stats_RestrictionTestResult r;
  /* LR: 2 * 1.92073 ~ 3.84146 is the 95% point of chi-square(1). */
  CHECK_OK(datamunge_stats_likelihood_ratio_test(-10.0, -10.0 - 3.841458820694124 / 2, 1, &r));
  CHECK_NEAR(r.p_value, 0.05, 1e-9);
  CHECK(r.rank == 1);
  CHECK_STR(r.method, "Likelihood-ratio test");
  CHECK_STATUS(datamunge_stats_likelihood_ratio_test(-10.0, -9.0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood_ratio_test: restricted log likelihood exceeds the full one");
  CHECK_STATUS(datamunge_stats_likelihood_ratio_test(NAN, -9.0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Wald with identity covariance and R = I: statistic = |theta - values|^2. */
  const double theta[2] = {1.0, 2.0};
  const double id[4] = {1, 0, 0, 1};
  const double values[2] = {0.0, 0.0};
  CHECK_OK(datamunge_stats_wald_test(datamunge_cvec_f64_of(theta, 2), datamunge_cmat_f64_of(id, 2, 2),
                                     datamunge_cmat_f64_of(id, 2, 2), values, 2, false, &r));
  CHECK_NEAR(r.statistic, 5.0, 1e-12);
  CHECK(r.rank == 2);
  CHECK_NEAR(r.p_value, exp(-2.5), 1e-12); /* chi-square(2) tail is exp(-x/2) */
  CHECK_STR(r.method, "Wald test (observed information)");
  /* Duplicate restrictions: rank 1 through the pseudo-inverse. */
  const double dup[4] = {1, 0, 1, 0};
  const double dv[2] = {0.0, 0.0};
  CHECK_OK(datamunge_stats_wald_test(datamunge_cvec_f64_of(theta, 2), datamunge_cmat_f64_of(id, 2, 2),
                                     datamunge_cmat_f64_of(dup, 2, 2), dv, 2, true, &r));
  CHECK(r.rank == 1);
  CHECK_NEAR(r.statistic, 1.0, 1e-12);
  CHECK_STR(r.method, "Wald test (sandwich covariance)");
  CHECK_STATUS(datamunge_stats_wald_test(datamunge_cvec_f64_of(theta, 2), datamunge_cmat_f64_of(id, 2, 2),
                                         datamunge_cmat_f64_of(dup, 2, 2), dv, 1, true, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wald_test: need a fitted model, a q x p restriction matrix and q values");

  /* Score test: u = column sums of scores, statistic u^T V u. */
  const double scores[4] = {1.0, 0.5, 1.0, 0.5}; /* u = (2, 1) */
  CHECK_OK(datamunge_stats_score_test(2, datamunge_cmat_f64_of(scores, 2, 2), 2, datamunge_cmat_f64_of(id, 2, 2), 1,
                                      &r));
  CHECK_NEAR(r.statistic, 5.0, 1e-12);
  CHECK_STR(r.method, "Rao score test (observed information)");
  CHECK_STATUS(datamunge_stats_score_test(2, datamunge_cmat_f64_of(scores, 2, 2), 2, datamunge_cmat_f64_of(id, 2, 2),
                                          3, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "score_test: rank must be in 1..p for an evaluated likelihood");
  const double nanv[4] = {NAN, 0, 0, 1};
  CHECK_STATUS(datamunge_stats_score_test(2, datamunge_cmat_f64_of(scores, 2, 2), 2, datamunge_cmat_f64_of(nanv, 2, 2),
                                          1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "score_test: observed information is singular");
  return check_finish();
}
