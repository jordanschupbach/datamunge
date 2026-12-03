/** @file meta_analysis_test.c
 *  @brief C tests for stats/meta_analysis.h: pooling, tau2 estimators, meta-regression, Egger test. */
#include <datamunge/stats/meta_analysis.h>

#include "../check.h"

#include <math.h>

static void test_common_effect(void) {
  const double y[] = {0.1, 0.3}, v[] = {0.01, 0.01};
  datamunge_stats_MetaAnalysis m;
  CHECK_OK(datamunge_stats_common_effect_meta(y, 2, v, 2, 0.95, &m));
  CHECK(m.k == 2);
  CHECK_NEAR(m.estimate, 0.2, 1e-15);
  CHECK_NEAR(m.standard_error, 1 / sqrt(200.0), 1e-15);
  CHECK_NEAR(m.weights[0], 0.5, 1e-15);
  CHECK_NEAR(m.q, 2, 1e-12);
  CHECK(m.q_df == 1);
  CHECK_NEAR(m.i2, 50, 1e-10);
  CHECK_NEAR(m.h2, 2, 1e-12);
  CHECK(m.tau2 == 0 && isnan(m.tau2_lower) && isnan(m.df) && m.variance_scale == 1 && m.converged);
  CHECK_NEAR(m.upper - m.estimate, 1.959963984540054 * m.standard_error, 1e-12);
  CHECK(m.prediction_lower == m.lower);
  datamunge_stats_MetaAnalysis_clear(&m);
  CHECK(m.weights == NULL);

  CHECK_STATUS(datamunge_stats_common_effect_meta(y, 2, v, 1, 0.95, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "common_effect_meta: need equal-length, nonempty effects and variances");
  const double bad_v[] = {0.01, 0};
  CHECK_STATUS(datamunge_stats_common_effect_meta(y, 2, bad_v, 2, 0.95, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "common_effect_meta: effects must be finite and variances positive");
  CHECK_STATUS(datamunge_stats_common_effect_meta(y, 2, v, 2, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "common_effect_meta: confidence must be in (0, 1)");
}

static void test_random_effects(void) {
  const double y[] = {0.0, 1.0, 0.2, 0.9}, v[] = {0.01, 0.01, 0.01, 0.01};
  /* Equal variances: DL, PM, REML all give the sample variance minus v. */
  const double expected = 0.7475 / 3 - 0.01;
  datamunge_stats_RandomEffectsOptions o = datamunge_stats_RandomEffectsOptions_default();
  CHECK(o.estimator == DATAMUNGE_STATS_TAU_REML && o.confidence == 0.95 && o.max_iterations == 1000);
  const int estimators[] = {DATAMUNGE_STATS_TAU_DERSIMONIAN_LAIRD, DATAMUNGE_STATS_TAU_PAULE_MANDEL,
                            DATAMUNGE_STATS_TAU_REML};
  for (int e = 0; e < 3; ++e) {
    o.estimator = estimators[e];
    datamunge_stats_MetaAnalysis m;
    CHECK_OK(datamunge_stats_random_effects_meta(y, 4, v, 4, &o, &m));
    CHECK_NEAR(m.tau2, expected, 1e-9);
    CHECK_NEAR(m.estimate, 0.525, 1e-12);
    CHECK_NEAR(m.tau, sqrt(m.tau2), 1e-15);
    CHECK(m.tau2_lower <= m.tau2 && m.tau2 <= m.tau2_upper);
    CHECK(m.prediction_lower < m.lower && m.upper < m.prediction_upper);
    CHECK(m.converged);
    datamunge_stats_MetaAnalysis_clear(&m);
  }
  o.estimator = DATAMUNGE_STATS_TAU_ML;
  datamunge_stats_MetaAnalysis ml;
  CHECK_OK(datamunge_stats_random_effects_meta(y, 4, v, 4, &o, &ml));
  CHECK_NEAR(ml.tau2, 0.7475 / 4 - 0.01, 1e-9);
  datamunge_stats_MetaAnalysis_clear(&ml);

  o.inference = DATAMUNGE_STATS_META_HARTUNG_KNAPP;
  o.estimator = DATAMUNGE_STATS_TAU_DERSIMONIAN_LAIRD;
  datamunge_stats_MetaAnalysis hk;
  CHECK_OK(datamunge_stats_random_effects_meta(y, 4, v, 4, &o, &hk));
  CHECK(hk.df == 3);
  CHECK_NEAR(hk.variance_scale, 1, 1e-9); /* the generalised Q equals k - 1 at the DL estimate here */
  datamunge_stats_MetaAnalysis_clear(&hk);

  o.t_prediction = 1;
  CHECK_STATUS(datamunge_stats_random_effects_meta(y, 2, v, 2, &o, &hk), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "random_effects_meta: need at least two studies (three for a t prediction interval)");
}

static void test_meta_regression(void) {
  const double y[] = {0.1, 0.3, 0.5, 0.7, 0.85}, v[] = {0.01, 0.01, 0.01, 0.01, 0.02};
  const double x[] = {0, 1, 2, 3, 4};
  datamunge_stats_MetaRegressionOptions o = datamunge_stats_MetaRegressionOptions_default();
  CHECK(!o.influence && o.model.estimator == DATAMUNGE_STATS_TAU_REML);
  datamunge_stats_MetaRegression r;
  CHECK_OK(datamunge_stats_meta_regression(y, 4, v, 4, datamunge_cmat_f64_of(x, 4, 1), &o, &r));
  CHECK(r.k == 4 && r.p == 2);
  CHECK_NEAR(r.coefficients[0], 0.1, 1e-12);
  CHECK_NEAR(r.coefficients[1], 0.2, 1e-12);
  CHECK_NEAR(r.tau2, 0, 1e-12);
  CHECK_NEAR(r.qe, 0, 1e-12);
  CHECK(r.influence.count == 0 && r.influence.hat == NULL);
  CHECK_NEAR(r.covariance[1], r.covariance[2], 1e-15);
  datamunge_stats_MetaRegression_clear(&r);

  o.influence = 1;
  CHECK_OK(datamunge_stats_meta_regression(y, 5, v, 5, datamunge_cmat_f64_of(x, 5, 1), &o, &r));
  CHECK(r.influence.count == 5 && r.influence.p == 2);
  double hat_sum = 0;
  for (size_t i = 0; i < 5; ++i) hat_sum += r.influence.hat[i];
  CHECK_NEAR(hat_sum, 2, 1e-10); /* trace of the hat matrix is p */
  datamunge_stats_MetaRegression_clear(&r);
  CHECK_STATUS(datamunge_stats_meta_regression(y, 3, v, 3, datamunge_cmat_f64_of(x, 3, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "meta_regression: influence diagnostics need k > p + 1");

  o.influence = 0;
  const double constant[] = {1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_meta_regression(y, 4, v, 4, datamunge_cmat_f64_of(constant, 4, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "meta_regression: a moderator is constant");
  CHECK_STATUS(datamunge_stats_meta_regression(y, 2, v, 2, datamunge_cmat_f64_of(x, 2, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "meta_regression: need a k x m moderator matrix with m >= 1 and k > m + 1");
}

static void test_egger(void) {
  const double y[] = {0.15, 0.25, 0.35, 0.45}, v[] = {0.01, 0.04, 0.09, 0.16};
  datamunge_stats_EggerOptions o = datamunge_stats_EggerOptions_default();
  datamunge_stats_EggerTest e;
  CHECK_OK(datamunge_stats_egger_test(y, 4, v, 4, &o, &e));
  CHECK_NEAR(e.limit_estimate, 0.05, 1e-12);
  CHECK_NEAR(e.slope, 1, 1e-12);
  CHECK(e.df == 2 && e.tau2 == 0);
  o.model = DATAMUNGE_STATS_SMALL_STUDY_RANDOM_EFFECTS;
  CHECK_OK(datamunge_stats_egger_test(y, 4, v, 4, &o, &e));
  CHECK_NEAR(e.slope, 1, 1e-9);
  CHECK(isnan(e.df));
  o.predictor = DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SAMPLE_SIZE;
  CHECK_STATUS(datamunge_stats_egger_test(y, 4, v, 4, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "egger_test: sample-size predictors need k positive sample sizes");
  CHECK_STATUS(datamunge_stats_egger_test(y, 2, v, 2, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "egger_test: need at least three studies");
  o = datamunge_stats_EggerOptions_default();
  const double same[] = {0.04, 0.04, 0.04, 0.04};
  CHECK_STATUS(datamunge_stats_egger_test(y, 4, same, 4, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "egger_test: the predictor is constant");
}

int main(void) {
  test_common_effect();
  test_random_effects();
  test_meta_regression();
  test_egger();
  return check_finish();
}
