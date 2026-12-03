/** @file partial_correlation_test.c
 *  @brief C tests for partial and semipartial correlations. */
#include <datamunge/stats/partial_correlation.h>

#include "../check.h"

int main(void) {
  const double x[] = {1, 3, 2, 5, 4, 6}, y[] = {2, 1, 4, 3, 6, 5};
  datamunge_stats_PartialOptions o = datamunge_stats_PartialOptions_default();
  datamunge_stats_AdjustedCorrelation r;
  /* No covariates: the ordinary Pearson correlation (sum of products 8.5 / 17.5). */
  CHECK_OK(datamunge_stats_partial_correlation(datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(y, 6), NULL, 0, &o,
                                               &r));
  CHECK_NEAR(r.estimate, 8.5 / 17.5, 1e-12);
  CHECK_NEAR(r.df, 4, 0);
  CHECK(r.lower < r.estimate && r.estimate < r.upper);
  CHECK(isnan(r.bootstrap_lower));

  const double z[] = {1, 2, 3, 4, 5, 6};
  datamunge_cvec_f64 cz = datamunge_cvec_f64_of(z, 6);
  CHECK_OK(datamunge_stats_partial_correlation(datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(y, 6), &cz, 1, &o,
                                               &r));
  CHECK(r.estimate > -1 && r.estimate < 1 && r.covariates == 1 && r.df == 3);
  o.bootstrap = 200;
  datamunge_stats_AdjustedCorrelation s;
  CHECK_OK(datamunge_stats_semipartial_correlation(datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(y, 6), &cz, 1,
                                                   &o, &s));
  CHECK(isnan(s.lower) && isnan(s.upper));
  CHECK_NEAR(s.statistic, r.statistic, 1e-12);
  CHECK(fabs(s.estimate) <= fabs(r.estimate) + 1e-12);
  CHECK(s.bootstrap_lower <= s.bootstrap_upper);

  o = datamunge_stats_PartialOptions_default();
  o.method = DATAMUNGE_STATS_PARTIAL_SPEARMAN;
  const double xm[] = {1, 10, 100, 1000, 10000, 100000};
  CHECK_OK(datamunge_stats_partial_correlation(datamunge_cvec_f64_of(xm, 6), datamunge_cvec_f64_of(z, 6), NULL, 0, &o,
                                               &r));
  CHECK_NEAR(r.estimate, 1, 1e-12);

  CHECK_STATUS(datamunge_stats_partial_correlation(datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(y, 5), NULL, 0,
                                                   &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "partial_correlation: all variables need the same length");
  datamunge_cvec_f64 two[2] = {cz, cz};
  CHECK_STATUS(datamunge_stats_semipartial_correlation(datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(y, 6), two,
                                                       2, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "partial correlation: covariates are collinear");

  /* Matrix form: for an identity covariance every partial correlation is 0. */
  const double id[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double pc[9], pp[9], sp[9], spp[9];
  CHECK_OK(datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64_of(id, 3, 3), 10,
                                                      datamunge_mat_f64_of(pc, 3, 3), datamunge_mat_f64_of(pp, 3, 3),
                                                      datamunge_mat_f64_of(sp, 3, 3), datamunge_mat_f64_of(spp, 3, 3)));
  CHECK(pc[0] == 1 && fabs(pc[1]) == 0 && pp[0] == 0);
  CHECK_NEAR(pp[1], 1, 1e-12);
  const double c2[] = {1, 0.5, 0.5, 1};
  CHECK_OK(datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64_of(c2, 2, 2), 10,
                                                      datamunge_mat_f64_of(pc, 2, 2), datamunge_mat_f64_of(pp, 2, 2),
                                                      datamunge_mat_f64_of(sp, 2, 2), datamunge_mat_f64_of(spp, 2, 2)));
  CHECK_NEAR(pc[1], 0.5, 1e-12);
  CHECK_NEAR(pp[1], spp[1], 0);
  CHECK_STATUS(datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64_of(c2, 2, 2), 2,
                                                          datamunge_mat_f64_of(pc, 2, 2), datamunge_mat_f64_of(pp, 2, 2),
                                                          datamunge_mat_f64_of(sp, 2, 2),
                                                          datamunge_mat_f64_of(spp, 2, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
