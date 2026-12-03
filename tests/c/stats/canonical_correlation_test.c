/** @file canonical_correlation_test.c
 *  @brief C tests for canonical correlation analysis (canonical_correlation.h). */
#include <datamunge/stats/canonical_correlation.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* One variable per view: the canonical correlation is |Pearson r|. */
  const double x[6] = {1, 2, 3, 4, 5, 7};
  const double y[6] = {2, 1, 4, 3, 6, 5};
  datamunge_stats_CanonicalCorrelationFit fit;
  CHECK_OK(datamunge_stats_canonical_correlation(datamunge_cmat_f64_of(x, 6, 1), datamunge_cmat_f64_of(y, 6, 1), 0, &fit));
  double mx = 0, my = 0, sxy = 0, sxx = 0, syy = 0;
  for (int i = 0; i < 6; ++i) mx += x[i] / 6, my += y[i] / 6;
  for (int i = 0; i < 6; ++i) sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx), syy += (y[i] - my) * (y[i] - my);
  const double r = sxy / sqrt(sxx * syy);
  CHECK(fit.pairs == 1);
  CHECK_NEAR(fit.correlations[0], fabs(r), 1e-14);
  CHECK_NEAR(fit.x_means[0], mx, 1e-14);
  CHECK_NEAR(fit.y_means[0], my, 1e-14);
  CHECK(fit.x_rank == 1 && fit.y_rank == 1);
  CHECK_NEAR(fit.x_loadings[0], 1, 1e-14);
  /* Scores have unit sample variance. */
  double v = 0;
  for (int i = 0; i < 6; ++i) v += fit.x_scores[i] * fit.x_scores[i] / 5;
  CHECK_NEAR(v, 1, 1e-13);
  CHECK(fit.test_count == 1);
  CHECK(fit.sequential_tests[0].first_component == 1 && fit.sequential_tests[0].df == 1);
  CHECK_NEAR(fit.sequential_tests[0].wilks_lambda, 1 - r * r, 1e-13);
  CHECK_NEAR(fit.sequential_tests[0].chi_squared, -(6 - 1 - 1.5) * log(1 - r * r), 1e-12);
  datamunge_stats_CanonicalCorrelationFit_clear(&fit);
  CHECK(fit.correlations == NULL);

  CHECK_STATUS(datamunge_stats_canonical_correlation(datamunge_cmat_f64_of(x, 1, 1), datamunge_cmat_f64_of(y, 1, 1), 0, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "canonical correlation: incompatible views, tolerance or nonfinite observations");
  const double flat[6] = {3, 3, 3, 3, 3, 3};
  CHECK_STATUS(datamunge_stats_canonical_correlation(datamunge_cmat_f64_of(flat, 6, 1), datamunge_cmat_f64_of(y, 6, 1), 0, &fit),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "canonical correlation: a view has no centered variation");
  return check_finish();
}
