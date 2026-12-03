/* C tests for stats/lmm.h: balanced one-way random intercept (closed-form REML), the profiled
 * criterion at theta = 0 (ordinary least squares), a random slope fit, and error paths. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/lmm.h>

#include <math.h>
#include <string.h>

static const double kTwoPi = 6.283185307179586476925286766559;

/* y = {1,2,3 | 5,6,7 | 2,3,4}, intercept only, groups a, b, c. */
static const double y9[9] = {1, 2, 3, 5, 6, 7, 2, 3, 4};
static const double ones9[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
static const size_t g9[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};

static datamunge_stats_LMMData one_way(int reml) {
  datamunge_stats_LMMData d;
  d.x = datamunge_cmat_f64_of(ones9, 9, 1);
  d.y = y9;
  d.z = datamunge_cmat_f64_of(ones9, 9, 1);
  d.group_index = g9;
  d.num_groups = 3;
  d.reml = reml;
  return d;
}

static void test_one_way_reml(void) {
  /* Balanced ANOVA: MSW = 1, MSB = 13, so REML gives sigma^2 = 1, tau^2 = (13 - 1) / 3 = 4. */
  const datamunge_stats_LMMData d = one_way(1);
  datamunge_stats_LMMOptions o = datamunge_stats_LMMOptions_default();
  CHECK(o.reml == 1 && o.de_population_size == 40 && o.de_max_generations == 300 && o.theta_bound == 5.0 &&
        o.seed == 42);
  datamunge_stats_LMMFit fit;
  CHECK_OK(datamunge_stats_lmm_fit(&d, &o, &fit));
  CHECK(fit.n == 9 && fit.p == 1 && fit.q == 1 && fit.num_groups == 3);
  CHECK_NEAR(fit.sigma2, 1.0, 1e-6);
  CHECK_NEAR(fit.sigma, 1.0, 1e-6);
  CHECK_NEAR(fit.random_effect_covariance[0], 4.0, 1e-5);
  CHECK_NEAR(fit.theta[0], 2.0, 1e-6);
  CHECK_NEAR(fit.lambda[0], 2.0, 1e-6);
  CHECK_NEAR(fit.coefficients[0], 11.0 / 3.0, 1e-9);
  /* Var(beta) = (sigma^2 + m tau^2) / (k m) = 13 / 9. */
  CHECK_NEAR(fit.fixed_effect_covariance[0], 13.0 / 9.0, 1e-5);
  CHECK_NEAR(fit.standard_errors[0], sqrt(13.0 / 9.0), 1e-5);
  CHECK_NEAR(fit.z_values[0], (11.0 / 3.0) / sqrt(13.0 / 9.0), 1e-5);
  CHECK(fit.p_values[0] > 0.0 && fit.p_values[0] < 0.01);
  /* BLUPs shrink the group deviations by tau^2 / (tau^2 + sigma^2 / m) = 12 / 13. */
  const double dev[3] = {2.0 - 11.0 / 3.0, 6.0 - 11.0 / 3.0, 3.0 - 11.0 / 3.0};
  for (int g = 0; g < 3; ++g) {
    CHECK_NEAR(fit.random_effects[g], 12.0 / 13.0 * dev[g], 1e-5);
    CHECK_NEAR(fit.conditional_variances[g], 4.0 / 13.0, 1e-5);
  }
  for (int i = 0; i < 9; ++i) {
    CHECK_NEAR(fit.fitted[i], fit.coefficients[0] + fit.random_effects[g9[i]], 1e-12);
    CHECK_NEAR(fit.residuals[i], y9[i] - fit.fitted[i], 1e-12);
  }
  /* The deviance is the criterion at the fitted theta; nearby theta values are not better. */
  double dev_at = 0.0, dev_lo = 0.0, dev_hi = 0.0, s2 = 0.0;
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, fit.theta, 1, &dev_at));
  CHECK(dev_at == fit.deviance);
  const double lo = fit.theta[0] - 0.01, hi = fit.theta[0] + 0.01;
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, &lo, 1, &dev_lo));
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, &hi, 1, &dev_hi));
  CHECK(dev_lo > fit.deviance && dev_hi > fit.deviance);
  CHECK_OK(datamunge_stats_lmm_residual_variance_at(&d, fit.theta, 1, &s2));
  CHECK(s2 == fit.sigma2);

  CHECK_NEAR(datamunge_stats_lmm_aic(fit.deviance, 1, 1), fit.deviance + 6.0, 1e-12);
  CHECK_NEAR(datamunge_stats_lmm_bic(fit.deviance, 1, 1, 9), fit.deviance + 3.0 * log(9.0), 1e-12);

  double sd = 0.0, corr = 0.0;
  const datamunge_cmat_f64 cov = datamunge_cmat_f64_of(fit.random_effect_covariance, 1, 1);
  datamunge_stats_lmm_random_effect_std_devs(cov, &sd);
  CHECK_NEAR(sd, 2.0, 1e-5);
  CHECK_OK(datamunge_stats_lmm_random_effect_correlation(cov, 0, 0, &corr));
  CHECK_NEAR(corr, 1.0, 1e-12);
  CHECK_STATUS(datamunge_stats_lmm_random_effect_correlation(cov, 1, 0, &corr), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "LMM::random_effect_correlation: index out of range");

  /* Unpooled estimates are the raw group deviations. */
  double ls[3], marginal[9];
  datamunge_stats_lmm_marginal_fitted_values(d.x, fit.coefficients, marginal);
  for (int i = 0; i < 9; ++i) CHECK(marginal[i] == fit.coefficients[0]);
  CHECK_OK(datamunge_stats_lmm_group_least_squares_effects(&d, fit.coefficients, ls));
  for (int g = 0; g < 3; ++g) {
    CHECK_NEAR(ls[g], dev[g], 1e-9);
    CHECK(fabs(fit.random_effects[g]) < fabs(ls[g]));
  }
  datamunge_stats_LMMFit_free(&fit);
  CHECK(fit.theta == NULL);
  datamunge_stats_LMMFit_free(NULL);
}

static void test_theta_zero_is_ols(void) {
  /* theta = 0: M = I, so ML deviance = n log(2 pi s2) + n with s2 = RSS / n, and REML adds
   * log|X^T X| with divisor n - p. */
  const double rss = 6.0 + 3.0 * (25.0 / 9.0 + 49.0 / 9.0 + 4.0 / 9.0); /* within + between = 32 */
  datamunge_stats_LMMData d = one_way(0);
  const double zero = 0.0;
  double dev = 0.0, s2 = 0.0;
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, &zero, 1, &dev));
  CHECK_OK(datamunge_stats_lmm_residual_variance_at(&d, &zero, 1, &s2));
  CHECK_NEAR(s2, rss / 9.0, 1e-12);
  CHECK_NEAR(dev, 9.0 * log(kTwoPi * rss / 9.0) + 9.0, 1e-10);
  d.reml = 1;
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, &zero, 1, &dev));
  CHECK_NEAR(dev, 8.0 * log(kTwoPi * rss / 8.0) + 8.0 + log(9.0), 1e-10);
}

static void test_random_slope(void) {
  /* Four groups with distinct intercepts and slopes; q = 2 gives three theta entries. */
  double design[80], z[80], y[40];
  size_t g[40];
  for (int i = 0; i < 40; ++i) {
    const int grp = i / 10;
    const double xv = (double)(i % 10) - 4.5;
    const double noise = ((i * 37) % 11 - 5) * 0.05;
    g[i] = (size_t)grp;
    y[i] = 1.0 + 0.5 * xv + (grp - 1.5) + 0.2 * (grp % 2 ? 1 : -1) * xv + noise;
    design[2 * i] = 1.0;
    design[2 * i + 1] = xv;
    z[2 * i] = 1.0;
    z[2 * i + 1] = xv;
  }
  datamunge_stats_LMMData d;
  d.x = datamunge_cmat_f64_of(design, 40, 2);
  d.y = y;
  d.z = datamunge_cmat_f64_of(z, 40, 2);
  d.group_index = g;
  d.num_groups = 4;
  d.reml = 0;
  datamunge_stats_LMMOptions o = datamunge_stats_LMMOptions_default();
  o.de_population_size = 20;
  o.de_max_generations = 60;
  datamunge_stats_LMMFit fit;
  CHECK_OK(datamunge_stats_lmm_fit(&d, &o, &fit));
  CHECK(fit.q == 2);
  CHECK(fit.theta[0] >= 0.0 && fit.theta[2] >= 0.0);
  CHECK(fit.lambda[1] == 0.0); /* upper triangle */
  CHECK_NEAR(fit.coefficients[1], 0.5, 0.05);
  /* Sigma is symmetric; sums of BLUPs are ~0 for balanced designs. */
  CHECK(fit.random_effect_covariance[1] == fit.random_effect_covariance[2]);
  double sum0 = 0.0;
  for (int k = 0; k < 4; ++k) sum0 += fit.random_effects[2 * k];
  CHECK_NEAR(sum0, 0.0, 1e-6);
  double dev = 0.0;
  CHECK_OK(datamunge_stats_lmm_deviance_at(&d, fit.theta, 3, &dev));
  CHECK(dev == fit.deviance);
  CHECK_STATUS(datamunge_stats_lmm_deviance_at(&d, fit.theta, 2, &dev), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM::deviance_at: theta must have q(q+1)/2 entries");
  CHECK_STATUS(datamunge_stats_lmm_residual_variance_at(&d, fit.theta, 1, &dev), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM::residual_variance_at: theta must have q(q+1)/2 entries");
  double cv = 0.0;
  CHECK_OK(datamunge_stats_lmm_random_effect_correlation(datamunge_cmat_f64_of(fit.random_effect_covariance, 2, 2), 1,
                                                         0, &cv));
  CHECK(cv >= -1.0 && cv <= 1.0);
  datamunge_stats_LMMFit_free(&fit);
}

static void test_errors(void) {
  datamunge_stats_LMMData d = one_way(1);
  const datamunge_stats_LMMOptions o = datamunge_stats_LMMOptions_default();
  datamunge_stats_LMMFit fit;
  memset(&fit, 0, sizeof fit);

  d.num_groups = 1;
  size_t one_group[9] = {0};
  d.group_index = one_group;
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM: grouping factor must have at least 2 distinct levels");

  d = one_way(1);
  d.num_groups = 2;
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM: group index out of range");

  d = one_way(1);
  d.x = datamunge_cmat_f64_of(ones9, 1, 1);
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM: response, design, random-effect design and group sizes must agree");

  d = one_way(1);
  d.z = datamunge_cmat_f64_of(ones9, 9, 0);
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM: random-effects term has no terms (no intercept, no slopes)");

  /* n <= p. */
  d = one_way(1);
  d.x = datamunge_cmat_f64_of(ones9, 1, 9);
  d.z = datamunge_cmat_f64_of(ones9, 1, 1);
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LMM: not enough complete observations to fit the fixed effects");

  /* Rank-deficient fixed effects (a zero column). */
  double x2[18];
  for (int i = 0; i < 9; ++i) {
    x2[2 * i] = 1.0;
    x2[2 * i + 1] = 0.0;
  }
  d = one_way(1);
  d.x = datamunge_cmat_f64_of(x2, 9, 2);
  datamunge_stats_LMMOptions small = o;
  small.de_population_size = 8;
  small.de_max_generations = 5;
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &small, &fit), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "LMM: fixed-effects design is rank-deficient");
  const double t = 1.0;
  double v = 0.0;
  CHECK_STATUS(datamunge_stats_lmm_deviance_at(&d, &t, 1, &v), DATAMUNGE_RUNTIME_ERROR);

  /* Search option errors come from DifferentialEvolution. */
  d = one_way(1);
  small.theta_bound = 0.0;
  CHECK_STATUS(datamunge_stats_lmm_fit(&d, &small, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DifferentialEvolution::optimize: lower_bound must be < upper_bound in every dimension");
  CHECK(fit.theta == NULL);
}

int main(void) {
  test_one_way_reml();
  test_theta_zero_is_ols();
  test_random_slope();
  test_errors();
  return check_finish();
}
