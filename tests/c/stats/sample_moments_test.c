/** @file sample_moments_test.c
 *  @brief C tests of weighted moments, shape, L-moments, Lorenz curves, Fieller sets and the delta method. */
#include "../check.h"

#include <datamunge/stats/sample_moments.h>

#include <math.h>

int main(void) {
  const double values[] = {1, 2, 3, 5, 5, 9};
  const double w[] = {1, 1, 1};
  const double fw[] = {1.5, 1, 1};
  const double x[] = {1, 2, 3, 4, 10};
  const double jac[] = {1, 1, 1, -1};
  const double cov[] = {2, 0.5, 0.5, 1};
  double mean[2], c[4], ps[6], vs[6], gini = 0, lo[2], hi[2], out[4];
  size_t count = 0;
  datamunge_stats_SampleShape s;
  datamunge_stats_SampleLMoments l;

  CHECK_OK(datamunge_stats_weighted_sample_moments(datamunge_cmat_f64_of(values, 3, 2), w, 3,
                                                   DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_ANALYTIC, mean, c));
  CHECK_NEAR(mean[0], 3, 1e-15);
  CHECK_NEAR(mean[1], 16.0 / 3, 1e-15);
  CHECK_NEAR(c[0], 4, 1e-14);
  CHECK_NEAR(c[1], c[2], 0);
  CHECK_STATUS(datamunge_stats_weighted_sample_moments(datamunge_cmat_f64_of(values, 3, 2), fw, 3,
                                                       DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_FREQUENCY, mean, c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "weighted_sample_moments: invalid weight");

  CHECK_OK(datamunge_stats_sample_shape(x, 5, 0, &s));
  CHECK(s.skewness > 1);
  CHECK_STATUS(datamunge_stats_sample_shape(w, 3, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sample_shape: positive variance required");

  CHECK_OK(datamunge_stats_sample_l_moments(x, 5, &l));
  CHECK_NEAR(l.location, 4, 1e-15);
  CHECK(l.has_ratios && l.scale > 0 && l.skewness > 0);
  {
    const double same[] = {2, 2, 2, 2};
    CHECK_OK(datamunge_stats_sample_l_moments(same, 4, &l));
    CHECK(!l.has_ratios && l.location == 2 && l.scale == 0);
  }

  CHECK_OK(datamunge_stats_lorenz_curve(x, 5, NULL, 0, ps, vs, &count, &gini));
  CHECK(count == 6);
  CHECK_NEAR(ps[1], 0.2, 1e-15);
  CHECK_NEAR(vs[1], 0.05, 1e-15);
  CHECK(ps[5] == 1 && vs[5] == 1);
  CHECK_NEAR(gini, 0.4, 1e-15);
  {
    const double neg[] = {-1, 2};
    CHECK_STATUS(datamunge_stats_lorenz_curve(neg, 2, NULL, 0, ps, vs, &count, &gini), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "lorenz_curve: expected nonnegative observations and weights");
  }

  CHECK_OK(datamunge_stats_fieller_confidence_set(2, 4, 0.01, 0.01, 0, 1.96, lo, hi, &count));
  CHECK(count == 1 && lo[0] < 0.5 && hi[0] > 0.5);
  CHECK_OK(datamunge_stats_fieller_confidence_set(2, 0.1, 0.01, 1, 0, 1.96, lo, hi, &count));
  CHECK(count == 2 && isinf(lo[0]) && isinf(hi[1]));
  CHECK_OK(datamunge_stats_fieller_confidence_set(3, 2, 0, 0, 0, 1.96, lo, hi, &count));
  CHECK(count == 1 && lo[0] == 1.5 && hi[0] == 1.5);
  CHECK_STATUS(datamunge_stats_fieller_confidence_set(3, 2, 0, 1, 0.5, 1.96, lo, hi, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fieller_confidence_set: covariance matrix must be positive semidefinite");

  CHECK_OK(datamunge_stats_delta_method_covariance(datamunge_cmat_f64_of(jac, 2, 2), datamunge_cmat_f64_of(cov, 2, 2),
                                                   out));
  CHECK_NEAR(out[0], 4, 1e-15);
  CHECK_NEAR(out[3], 2, 1e-15);
  CHECK_NEAR(out[1], 1, 1e-15);
  CHECK_NEAR(out[2], 1, 1e-15);
  CHECK_STATUS(datamunge_stats_delta_method_covariance(datamunge_cmat_f64_of(jac, 2, 2),
                                                       datamunge_cmat_f64_of(cov, 1, 2), out),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
