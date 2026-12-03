/** @file copula_test.c
 *  @brief C tests of elliptical copulas (datamunge/stats/copula.h).
 */
#include <datamunge/stats/copula.h>

#include "../check.h"

int main(void) {
  /* Pseudo-observations: average ranks over n + 1. */
  const double x[8] = {3, 10, 1, 20, 3, 30, 5, 40};
  double u[8];
  CHECK_OK(datamunge_stats_pseudo_observations(datamunge_cmat_f64_of(x, 4, 2), u));
  CHECK_NEAR(u[0], 2.5 / 5, 1e-15);
  CHECK_NEAR(u[2], 1.0 / 5, 1e-15);
  CHECK_NEAR(u[4], 2.5 / 5, 1e-15);
  CHECK_NEAR(u[6], 4.0 / 5, 1e-15);
  CHECK_NEAR(u[7], 4.0 / 5, 1e-15);
  CHECK_STATUS(datamunge_stats_pseudo_observations(datamunge_cmat_f64_of(x, 1, 2), u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pseudo_observations: need at least two rows");

  /* The independence copula has zero log density. */
  const double identity[4] = {1, 0, 0, 1}, point[2] = {.3, .8};
  double v = 1;
  CHECK_OK(datamunge_stats_copula_log_density(point, 2, datamunge_cmat_f64_of(identity, 2, 2),
                                              DATAMUNGE_STATS_COPULA_GAUSSIAN, INFINITY, &v));
  CHECK_NEAR(v, 0, 1e-15);
  CHECK_STATUS(datamunge_stats_copula_log_density(point, 2, datamunge_cmat_f64_of(identity, 2, 2),
                                                  DATAMUNGE_STATS_COPULA_STUDENT_T, 0, &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "copula_log_density: df must be positive");

  CHECK_OK(datamunge_stats_t_copula_tail_dependence(1, 4, &v));
  CHECK_NEAR(v, 1, 1e-12);
  CHECK_OK(datamunge_stats_t_copula_tail_dependence(.5, INFINITY, &v));
  CHECK(v == 0);

  /* Simulate a correlated Gaussian copula and recover the correlation. */
  const double cor[4] = {1, .7, .7, 1};
  enum { N = 400 };
  static double sim[2 * N];
  CHECK_OK(datamunge_stats_simulate_copula(datamunge_cmat_f64_of(cor, 2, 2), DATAMUNGE_STATS_COPULA_GAUSSIAN, INFINITY, N,
                                           42, sim));
  int inside = 1;
  for (int i = 0; i < 2 * N; ++i)
    if (!(sim[i] > 0 && sim[i] < 1)) inside = 0;
  CHECK(inside);
  datamunge_stats_CopulaFit fit;
  CHECK_OK(datamunge_stats_fit_copula(datamunge_cmat_f64_of(sim, N, 2), NULL, &fit));
  CHECK(fit.d == 2 && fit.n == N && fit.parameters == 1 && isinf(fit.df) && !fit.projected);
  CHECK_NEAR(fit.correlation[1], .7, .08);
  CHECK(fit.correlation[0] == 1 && fit.tail_dependence[1] == 0 && fit.tail_dependence[0] == 1);
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 2, 1e-12);
  datamunge_stats_CopulaFit_clear(&fit);

  datamunge_stats_CopulaOptions o = datamunge_stats_CopulaOptions_default();
  o.family = DATAMUNGE_STATS_COPULA_STUDENT_T;
  o.method = DATAMUNGE_STATS_COPULA_KENDALL_INVERSION;
  CHECK_OK(datamunge_stats_fit_copula(datamunge_cmat_f64_of(sim, N, 2), &o, &fit));
  CHECK(fit.parameters == 2 && fit.df >= .5 && fit.df <= 1000 && fit.tail_dependence[1] > 0);
  datamunge_stats_CopulaFit_clear(&fit);

  CHECK_STATUS(datamunge_stats_fit_copula(datamunge_cmat_f64_of(sim, 2, 2), NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_copula: need d >= 2 columns and n > d rows");
  const double singular[4] = {1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_simulate_copula(datamunge_cmat_f64_of(singular, 2, 2), DATAMUNGE_STATS_COPULA_GAUSSIAN, 1,
                                               1, 1, sim),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_copula: correlation must be positive definite");
  return check_finish();
}
