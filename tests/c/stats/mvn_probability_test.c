/* C tests for datamunge/stats/mvn_probability.h. */
#include <datamunge/stats/mvn_probability.h>

#include "../check.h"

#include <math.h>

int main(void) {
  const datamunge_stats_MvnProbabilityOptions o = {1e-4, 100000, 12, 1};
  datamunge_stats_MvnProbability r;
  /* Independent standard bivariate normal: P(X <= 0, Y <= 0) = 1/4. */
  const double id[] = {1, 0, 0, 1}, zero[] = {0, 0};
  CHECK_OK(datamunge_stats_mvn_cdf(zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), &o, &r));
  CHECK_NEAR(r.value, .25, 1e-4);
  CHECK(r.converged && r.points > 0);
  /* Correlation rho: P = 1/4 + asin(rho) / (2 pi). */
  const double rho = .5, cov[] = {1, rho, rho, 1};
  CHECK_OK(datamunge_stats_mvn_cdf(zero, 2, zero, 2, datamunge_cmat_f64_of(cov, 2, 2), &o, &r));
  CHECK_NEAR(r.value, .25 + asin(rho) / (2 * 3.14159265358979323846), 3e-4);
  /* One dimension is exact. */
  const double lo1[] = {-1.96}, hi1[] = {1.96}, m1[] = {0}, v1[] = {1};
  CHECK_OK(datamunge_stats_mvn_rectangle_probability(lo1, 1, hi1, 1, m1, 1, datamunge_cmat_f64_of(v1, 1, 1), &o, &r));
  CHECK_NEAR(r.value, .95, 1e-4);
  CHECK(r.points == 1 && r.converged);
  /* Student t, one dimension, symmetric. */
  const double z1[] = {0}, inf1[] = {INFINITY};
  CHECK_OK(datamunge_stats_mvt_rectangle_probability(z1, 1, inf1, 1, m1, 1, datamunge_cmat_f64_of(v1, 1, 1), 3.0, &o, &r));
  CHECK_NEAR(r.value, .5, 1e-12);
  /* Bivariate t, orthant probability is also 1/4 for zero correlation. */
  const double mi[] = {-INFINITY, -INFINITY};
  CHECK_OK(datamunge_stats_mvt_rectangle_probability(mi, 2, zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), 4.0, &o, &r));
  CHECK_NEAR(r.value, .25, 1e-3);
  /* A degenerate rectangle has probability zero. */
  CHECK_OK(datamunge_stats_mvn_rectangle_probability(zero, 2, zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), &o, &r));
  CHECK(r.value == 0 && r.converged);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_mvt_rectangle_probability(mi, 2, zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), 0.0, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mvt_rectangle_probability: degrees of freedom must be positive");
  CHECK_STATUS(datamunge_stats_mvn_cdf(zero, 2, zero, 1, datamunge_cmat_f64_of(id, 2, 2), &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "multivariate rectangle probability: bounds, mean and covariance must have matching nonzero size");
  const double npd[] = {1, 2, 2, 1};
  CHECK_STATUS(datamunge_stats_mvn_cdf(zero, 2, zero, 2, datamunge_cmat_f64_of(npd, 2, 2), &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mvn_rectangle_probability: covariance must be positive definite");
  const double asym[] = {1, .2, .3, 1};
  CHECK_STATUS(datamunge_stats_mvn_cdf(zero, 2, zero, 2, datamunge_cmat_f64_of(asym, 2, 2), &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multivariate rectangle probability: covariance must be finite and symmetric");
  const datamunge_stats_MvnProbabilityOptions bad = {1e-4, 100000, 1, 1};
  CHECK_STATUS(datamunge_stats_mvn_cdf(zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), &bad, &r), DATAMUNGE_INVALID_ARGUMENT);
  const double rev_lo[] = {1, 0};
  CHECK_STATUS(datamunge_stats_mvn_rectangle_probability(rev_lo, 2, zero, 2, zero, 2, datamunge_cmat_f64_of(id, 2, 2), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
