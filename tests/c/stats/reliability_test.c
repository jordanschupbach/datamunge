/** @file reliability_test.c
 *  @brief C tests for Cronbach's alpha, the one-factor model and McDonald's omega. */
#include <datamunge/stats/reliability.h>

#include "../check.h"

int main(void) {
  /* Two parallel items x and x + 1: alpha = 1, item-rest correlation 1. */
  const double par[] = {1, 2, 2, 3, 3, 4, 5, 6};
  datamunge_stats_AlphaEstimate a;
  CHECK_OK(datamunge_stats_cronbach_alpha(datamunge_cmat_f64_of(par, 4, 2), 0.95, &a));
  CHECK(a.n == 4 && a.items == 2);
  CHECK_NEAR(a.alpha, 1, 1e-14);
  CHECK_NEAR(a.average_r, 1, 1e-14);
  CHECK_NEAR(a.item_statistics[0].mean, 2.75, 1e-15);
  CHECK_NEAR(a.item_statistics[0].item_rest, 1, 1e-14);
  CHECK(isnan(a.item_statistics[0].alpha_if_deleted));
  datamunge_stats_AlphaEstimate_clear(&a);
  CHECK(a.item_statistics == NULL);

  /* Three items: alpha = 3/2 (1 - trace/total) with the hand-computed covariance. */
  const double x[] = {1, 2, 1, 2, 2, 3, 3, 3, 2, 4, 5, 5, 5, 4, 4};
  CHECK_OK(datamunge_stats_cronbach_alpha(datamunge_cmat_f64_of(x, 5, 3), 0.9, &a));
  CHECK(a.alpha > 0.85 && a.alpha < 1);
  CHECK(a.feldt_lower < a.alpha && a.alpha < a.feldt_upper);
  CHECK(a.asymptotic_lower < a.alpha && a.alpha < a.asymptotic_upper);
  datamunge_stats_AlphaEstimate_clear(&a);
  CHECK_STATUS(datamunge_stats_cronbach_alpha(datamunge_cmat_f64_of(x, 2, 3), 0.9, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cronbach_alpha: too few items or respondents");
  CHECK_STATUS(datamunge_stats_cronbach_alpha(datamunge_cmat_f64_of(x, 5, 3), 1, &a), DATAMUNGE_INVALID_ARGUMENT);

  /* Exact one-factor covariance: loadings .8,.7,.6 with unit variances. */
  const double l[] = {.8, .7, .6};
  double c[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) c[i * 3 + j] = i == j ? 1 : l[i] * l[j];
  datamunge_stats_OneFactorFit f;
  CHECK_OK(datamunge_stats_one_factor_fit(datamunge_cmat_f64_of(c, 3, 3), 1001, 100000, 1e-12, &f));
  CHECK(f.converged && !f.heywood && f.df == 0 && isnan(f.p_value));
  CHECK_NEAR(f.loadings[0] / sqrt(1000.0 / 1001), 0.8, 1e-6);
  CHECK_NEAR(f.chi_square, 0, 1e-8);
  datamunge_stats_OneFactorFit_clear(&f);
  c[1] = c[3] = 2;
  CHECK_STATUS(datamunge_stats_one_factor_fit(datamunge_cmat_f64_of(c, 3, 3), 100, 100, 1e-12, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_factor_fit: covariance must be positive definite");

  datamunge_stats_OmegaOptions o = datamunge_stats_OmegaOptions_default();
  o.replicates = 50;
  datamunge_stats_OmegaEstimate w;
  CHECK_OK(datamunge_stats_mcdonald_omega(datamunge_cmat_f64_of(x, 5, 3), &o, &w));
  CHECK(w.n == 5 && w.fit.items == 3 && w.omega > 0 && w.omega <= 1);
  CHECK(w.replicates <= 50 && (w.replicates == 0 || w.omega_lower <= w.omega_upper));
  datamunge_stats_OmegaEstimate_clear(&w);
  o.replicates = 0;
  CHECK_OK(datamunge_stats_mcdonald_omega(datamunge_cmat_f64_of(x, 5, 3), &o, &w));
  CHECK(w.replicates == 0 && isnan(w.omega_lower));
  datamunge_stats_OmegaEstimate_clear(&w);
  CHECK_STATUS(datamunge_stats_mcdonald_omega(datamunge_cmat_f64_of(par, 4, 2), NULL, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mcdonald_omega: too few items or respondents");
  return check_finish();
}
