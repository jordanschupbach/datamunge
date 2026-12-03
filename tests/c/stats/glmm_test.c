/* C tests for stats/glmm.h: hand-computed first PQL updates (Poisson and binomial, known SD), the
 * analytic first working variance, the working criterion at chosen factors, the zero-variance
 * GLM limit, helpers, the simulator and error paths. */
#include "../check.h"

#include <datamunge/stats/glmm.h>

#include <math.h>
#include <string.h>

static const double kTwoPi = 6.283185307179586476925286766559;

static const double ones4[4] = {1, 1, 1, 1};
static const double counts4[4] = {1, 3, 5, 7};
static const size_t g4[4] = {0, 0, 1, 1};
static const double ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
static const double binary8[8] = {0, 0, 0, 1, 0, 1, 1, 1};
static const size_t g8[8] = {0, 0, 0, 0, 1, 1, 1, 1};

static datamunge_stats_GLMMData counts_data(void) {
  datamunge_stats_GLMMData d;
  d.x = datamunge_cmat_f64_of(ones4, 4, 1);
  d.y = counts4;
  d.z = datamunge_cmat_f64_of(ones4, 4, 1);
  d.group_index = g4;
  d.num_groups = 2;
  d.family = DATAMUNGE_STATS_GLMM_POISSON;
  d.has_intercept = 1;
  return d;
}

static datamunge_stats_GLMMOptions known_sd(datamunge_stats_GLMMFamily family, double sd, size_t iterations) {
  datamunge_stats_GLMMOptions o = datamunge_stats_GLMMOptions_default();
  o.family = family;
  o.has_fixed_random_intercept_sd = 1;
  o.fixed_random_intercept_sd = sd;
  o.max_iterations = iterations;
  return o;
}

static void test_defaults(void) {
  const datamunge_stats_GLMMOptions o = datamunge_stats_GLMMOptions_default();
  CHECK(o.family == DATAMUNGE_STATS_GLMM_BINOMIAL && o.max_iterations == 20 && o.tol == 1e-6 &&
        o.de_population_size == 30 && o.de_max_generations == 150 && o.theta_bound == 5.0 && o.seed == 42 &&
        !o.has_fixed_random_intercept_sd);
  CHECK_OK(datamunge_stats_glmm_check_options(&o));
}

static void test_poisson_first_update(void) {
  const datamunge_stats_GLMMData d = counts_data();
  const datamunge_stats_GLMMOptions o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, 1.0, 1);
  datamunge_stats_GLMMFit fit;
  CHECK_OK(datamunge_stats_glmm_fit(&d, &o, &fit));
  CHECK(fit.n == 4 && fit.p == 1 && fit.q == 1 && fit.num_groups == 2);
  CHECK(fit.iterations == 1 && !fit.converged && !fit.covariance_at_boundary);
  CHECK_NEAR(fit.coefficients[0], log(4.0), 1e-12);
  CHECK_NEAR(fit.random_effects[0], -4.0 / 9, 1e-12);
  CHECK_NEAR(fit.random_effects[1], 4.0 / 9, 1e-12);
  CHECK_NEAR(fit.theta_path[0], 1.0, 0.0);
  CHECK_NEAR(fit.beta_path[0], log(4.0), 1e-15);
  CHECK_NEAR(fit.beta_path[1], fit.coefficients[0], 0.0);
  CHECK_NEAR(fit.effects_path[0], 0.0, 0.0);
  CHECK_NEAR(fit.random_effect_covariance[0], 1.0, 0.0);
  CHECK_NEAR(fit.lambda[0], 1.0, 0.0);
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(fit.linear_predictors[i], fit.coefficients[0] + fit.random_effects[g4[i]], 1e-14);
    CHECK_NEAR(fit.fitted[i], exp(fit.linear_predictors[i]), 1e-12);
  }
  CHECK(fit.standard_errors[0] > 0.0);
  CHECK_NEAR(fit.z_values[0], fit.coefficients[0] / fit.standard_errors[0], 1e-15);
  CHECK_NEAR(fit.criterion_path[0], fit.criterion_path[0], 0.0);

  /* The working model of update 0: mu = 4, weight 4, z = log 4 + (y - 4) / 4. */
  double eta[4], mu[4], w[4], z[4];
  CHECK_OK(datamunge_stats_glmm_working_data(&d, fit.beta_path, fit.effects_path, 0, fit.iterations, eta, mu, w, z));
  CHECK_NEAR(w[0], 4.0, 1e-12);
  CHECK_NEAR(z[0], log(4.0) - 0.75, 1e-12);
  CHECK_STATUS(datamunge_stats_glmm_working_data(&d, NULL, NULL, 1, fit.iterations, eta, mu, w, z),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "GLMM::working_data: iteration out of range");

  double fixed[4], resid[4];
  datamunge_stats_glmm_training_details(&d, fit.coefficients, fit.fitted, fixed, resid);
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(fixed[i], exp(fit.coefficients[0]), 1e-12);
    CHECK_NEAR(resid[i], (counts4[i] - fit.fitted[i]) / sqrt(fit.fitted[i]), 1e-15);
  }
  CHECK_NEAR(datamunge_stats_glmm_aic(fit.working_criterion, 1, 1, 1), fit.working_criterion + 2.0, 1e-12);
  CHECK_NEAR(datamunge_stats_glmm_bic(fit.working_criterion, 1, 1, 0, 4), fit.working_criterion + 2.0 * log(4.0),
             1e-12);
  datamunge_stats_GLMMFit_free(&fit);
  CHECK(fit.coefficients == NULL && fit.beta_path == NULL);
  datamunge_stats_GLMMFit_free(NULL);
}

static void test_binomial_first_update(void) {
  datamunge_stats_GLMMData d;
  d.x = datamunge_cmat_f64_of(ones8, 8, 1);
  d.y = binary8;
  d.z = datamunge_cmat_f64_of(ones8, 8, 1);
  d.group_index = g8;
  d.num_groups = 2;
  d.family = DATAMUNGE_STATS_GLMM_BINOMIAL;
  d.has_intercept = 1;
  const datamunge_stats_GLMMOptions o = known_sd(DATAMUNGE_STATS_GLMM_BINOMIAL, 1.0, 1);
  datamunge_stats_GLMMFit fit;
  CHECK_OK(datamunge_stats_glmm_fit(&d, &o, &fit));
  CHECK_NEAR(fit.coefficients[0], 0.0, 1e-12);
  CHECK_NEAR(fit.random_effects[0], -0.5, 1e-12);
  CHECK_NEAR(fit.random_effects[1], 0.5, 1e-12);
  CHECK(!fit.converged);
  double eta[8], mu[8], w[8], z[8];
  CHECK_OK(datamunge_stats_glmm_working_data(&d, fit.beta_path, fit.effects_path, 0, 1, eta, mu, w, z));
  CHECK_NEAR(w[0], 0.25, 1e-12);
  CHECK_NEAR(z[0], -2.0, 1e-12);
  datamunge_stats_GLMMFit_free(&fit);
}

static void test_estimated_first_variance(void) {
  const datamunge_stats_GLMMData d = counts_data();
  datamunge_stats_GLMMOptions o = datamunge_stats_GLMMOptions_default();
  o.family = DATAMUNGE_STATS_GLMM_POISSON;
  o.max_iterations = 1;
  datamunge_stats_GLMMFit fit;
  CHECK_OK(datamunge_stats_glmm_fit(&d, &o, &fit));
  CHECK_NEAR(fit.random_effect_covariance[0], 0.125, 1e-7);
  CHECK_NEAR(fit.random_effects[0], -0.25, 1e-7);
  const double taus[4] = {0.0, 0.2, 0.5, 1.0};
  for (int i = 0; i < 4; ++i) {
    const double tau = taus[i];
    const double variance = tau * tau + 0.125;
    const double expected =
        4 * log(kTwoPi) + 2 * (-log(4.0) + log(0.25 + 2 * tau * tau)) + 1.0 + 0.5 / variance;
    double got = 0.0;
    CHECK_OK(datamunge_stats_glmm_working_criterion_at(&d, fit.beta_path, fit.effects_path, 0, fit.iterations, &tau, 1,
                                                       &got));
    CHECK_NEAR(got, expected, 1e-11);
  }
  const double two[2] = {1, 2};
  double got = 0.0;
  CHECK_STATUS(datamunge_stats_glmm_working_criterion_at(&d, fit.beta_path, fit.effects_path, 0, 1, two, 2, &got),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: wrong covariance-factor dimension");
  const double bad = NAN;
  CHECK_STATUS(datamunge_stats_glmm_working_criterion_at(&d, fit.beta_path, fit.effects_path, 0, 1, &bad, 1, &got),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: factor entries must be finite");
  const double one = 1.0;
  CHECK_STATUS(datamunge_stats_glmm_working_criterion_at(&d, NULL, NULL, 1, 1, &one, 1, &got), DATAMUNGE_OUT_OF_RANGE);
  datamunge_stats_GLMMFit_free(&fit);
}

static void test_zero_variance_is_glm(void) {
  /* With D = 0 the PQL fixed point is the Poisson GLM: beta = log(mean y) = log 4. */
  const datamunge_stats_GLMMData d = counts_data();
  datamunge_stats_GLMMOptions o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, 0.0, 50);
  datamunge_stats_GLMMFit fit;
  CHECK_OK(datamunge_stats_glmm_fit(&d, &o, &fit));
  CHECK(fit.converged && fit.covariance_at_boundary);
  CHECK_NEAR(fit.coefficients[0], log(4.0), 1e-9);
  /* GLM variance 1 / (n mu) = 1 / 16. */
  CHECK_NEAR(fit.fixed_effect_covariance[0], 1.0 / 16.0, 1e-9);
  CHECK(fit.random_effects[0] == 0.0 && fit.random_effects[1] == 0.0);
  datamunge_stats_GLMMFit_free(&fit);
}

static void test_helpers(void) {
  CHECK_NEAR(datamunge_stats_glmm_inverse_link(DATAMUNGE_STATS_GLMM_BINOMIAL, 0.0), 0.5, 0.0);
  CHECK_NEAR(datamunge_stats_glmm_inverse_link(DATAMUNGE_STATS_GLMM_BINOMIAL, -800.0), 0.0, 0.0);
  CHECK_NEAR(datamunge_stats_glmm_inverse_link(DATAMUNGE_STATS_GLMM_BINOMIAL, 800.0), 1.0, 0.0);
  CHECK_NEAR(datamunge_stats_glmm_inverse_link(DATAMUNGE_STATS_GLMM_POISSON, 1.0), exp(1.0), 0.0);
  CHECK(isinf(datamunge_stats_glmm_inverse_link(DATAMUNGE_STATS_GLMM_POISSON, 800.0)));

  const double cov[4] = {4.0, 1.0, 1.0, 1.0};
  const datamunge_cmat_f64 c = datamunge_cmat_f64_of(cov, 2, 2);
  double sd[2];
  datamunge_stats_glmm_random_effect_std_devs(c, sd);
  CHECK_NEAR(sd[0], 2.0, 0.0);
  CHECK_NEAR(sd[1], 1.0, 0.0);
  double r = 0.0;
  CHECK_OK(datamunge_stats_glmm_random_effect_correlation(c, 0, 1, &r));
  CHECK_NEAR(r, 0.5, 1e-15);
  CHECK_STATUS(datamunge_stats_glmm_random_effect_correlation(c, 2, 0, &r), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "GLMM: random-effect correlation coordinate out of range");
  const double zero_cov[4] = {0.0, 0.0, 0.0, 1.0};
  CHECK_OK(datamunge_stats_glmm_random_effect_correlation(datamunge_cmat_f64_of(zero_cov, 2, 2), 0, 1, &r));
  CHECK(r == 0.0);

  const double theta[3] = {3.0, 3.0, 4.0};
  double tsd[2];
  datamunge_stats_glmm_theta_std_devs(theta, 2, tsd);
  CHECK_NEAR(tsd[0], 3.0, 0.0);
  CHECK_NEAR(tsd[1], 5.0, 0.0);

  const double ok_y[3] = {0, 2, 5};
  CHECK_OK(datamunge_stats_glmm_validate_response(DATAMUNGE_STATS_GLMM_POISSON, ok_y, 3));
  CHECK_STATUS(datamunge_stats_glmm_validate_response(DATAMUNGE_STATS_GLMM_BINOMIAL, ok_y, 3),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: binomial response must be exactly zero or one");
  const double frac[1] = {0.5};
  CHECK_STATUS(datamunge_stats_glmm_validate_response(DATAMUNGE_STATS_GLMM_POISSON, frac, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: Poisson response must be a nonnegative integer");
  const double inf[1] = {INFINITY};
  CHECK_STATUS(datamunge_stats_glmm_validate_response(DATAMUNGE_STATS_GLMM_POISSON, inf, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: response must be finite");
}

static void test_errors(void) {
  datamunge_stats_GLMMData d = counts_data();
  datamunge_stats_GLMMOptions o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, 1.0, 5);
  datamunge_stats_GLMMFit fit;
  memset(&fit, 0, sizeof fit);

  o.tol = 0.0;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: invalid outer iteration, tolerance or covariance bound");
  o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, -1.0, 5);
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: known random-intercept SD must be finite and nonnegative");
  o = datamunge_stats_GLMMOptions_default();
  o.de_population_size = 3;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: DE requires at least four candidates and positive generations");
  o.family = (datamunge_stats_GLMMFamily)9;
  CHECK_STATUS(datamunge_stats_glmm_check_options(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: unsupported family");

  o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, 1.0, 5);
  d.num_groups = 1;
  const size_t one_group[4] = {0, 0, 0, 0};
  d.group_index = one_group;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: grouping factor must have at least 2 distinct levels");
  d = counts_data();
  const size_t bad_group[4] = {0, 0, 1, 2};
  d.group_index = bad_group;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: group index out of range");
  d = counts_data();
  const double frac[4] = {1, 3, 5.5, 7};
  d.y = frac;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: Poisson response must be a nonnegative integer");
  d = counts_data();
  d.x = datamunge_cmat_f64_of(ones4, 1, 1);
  d.z = datamunge_cmat_f64_of(ones4, 1, 1);
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  d = counts_data();
  const double slopes[8] = {1, 0.5, 1, 0.1, 1, -0.2, 1, 0.7};
  d.z = datamunge_cmat_f64_of(slopes, 4, 2);
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLMM: a known intercept SD requires random-intercept-only structure");
  CHECK(fit.coefficients == NULL);
}

static void test_rank_deficient(void) {
  /* Six rows, two identical fixed columns: the runtime failure of the working profile. */
  static const double x[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  static const double y[6] = {1, 2, 3, 4, 5, 6};
  static const size_t g[6] = {0, 0, 0, 1, 1, 1};
  datamunge_stats_GLMMData d;
  d.x = datamunge_cmat_f64_of(x, 6, 2);
  d.y = y;
  d.z = datamunge_cmat_f64_of(ones8, 6, 1);
  d.group_index = g;
  d.num_groups = 2;
  d.family = DATAMUNGE_STATS_GLMM_POISSON;
  d.has_intercept = 1;
  const datamunge_stats_GLMMOptions o = known_sd(DATAMUNGE_STATS_GLMM_POISSON, 1.0, 5);
  datamunge_stats_GLMMFit fit;
  CHECK_STATUS(datamunge_stats_glmm_fit(&d, &o, &fit), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GLMM: fixed-effects design is rank-deficient");
}

static void test_simulation(void) {
  datamunge_stats_GLMMSimulation a, b;
  CHECK_OK(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_POISSON, 4, 4, 1, 0.3, 0.5, 42, &a));
  CHECK_OK(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_POISSON, 4, 10, 1, 0.3, 0.5, 42, &b));
  CHECK(a.n == 16 && b.n == 40);
  for (size_t g = 0; g < 4; ++g) {
    CHECK(a.true_effect[4 * g] == b.true_effect[10 * g]);
    for (size_t i = 4 * g; i < 4 * g + 4; ++i) {
      CHECK(a.true_effect[i] == a.true_effect[4 * g]);
      CHECK(a.y[i] == floor(a.y[i]) && a.y[i] >= 0.0);
      CHECK_NEAR(a.true_mean[i], exp(1 + 0.3 * a.x[i] + a.true_effect[i]), 1e-12);
    }
    CHECK(a.x[4 * g] == -1.0 && a.x[4 * g + 3] == 1.0);
  }
  datamunge_stats_GLMMSimulation_free(&a);
  datamunge_stats_GLMMSimulation_free(&b);
  CHECK(a.x == NULL);

  /* Large means use the PTRS branch: the sample mean is close to the generating mean. */
  CHECK_OK(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_POISSON, 2, 4000, log(50.0), 0.0, 0.0,
                                                          7, &a));
  double sum = 0.0;
  for (size_t i = 0; i < a.n; ++i) sum += a.y[i];
  CHECK_NEAR(sum / (double)a.n, 50.0, 0.5);
  datamunge_stats_GLMMSimulation_free(&a);

  CHECK_OK(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_BINOMIAL, 3, 2000, 0.0, 0.0, 0.0, 3, &a));
  sum = 0.0;
  for (size_t i = 0; i < a.n; ++i) {
    CHECK(a.y[i] == 0.0 || a.y[i] == 1.0);
    sum += a.y[i];
  }
  CHECK_NEAR(sum / (double)a.n, 0.5, 0.03);
  datamunge_stats_GLMMSimulation_free(&a);

  CHECK_STATUS(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_POISSON, 1, 4, 0, 0, 1, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_glmm_random_intercepts: invalid parameters");
  CHECK_STATUS(datamunge_stats_glmm_simulate_random_intercepts(DATAMUNGE_STATS_GLMM_POISSON, 2, 4, 20, 0, 0, 1, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_glmm_random_intercepts: generating mean outside supported range");
}

int main(void) {
  test_defaults();
  test_poisson_first_update();
  test_binomial_first_update();
  test_estimated_first_variance();
  test_zero_variance_is_glm();
  test_helpers();
  test_errors();
  test_rank_deficient();
  test_simulation();
  return check_finish();
}
