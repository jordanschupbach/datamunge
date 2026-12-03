/* C tests of datamunge/stats/lm_specification.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/lm_specification.h>

#include <math.h>

int main(void) {
  /* Intercept-only model of y = (1, 3, 0, 4, 2, 8): fitted 3, residuals y - 3. */
  const double ones[6] = {1, 1, 1, 1, 1, 1};
  const double resid[6] = {-2, 0, -3, 1, -1, 5};
  const double fitted[6] = {3, 3, 3, 3, 3, 3};
  const double response[6] = {1, 3, 0, 4, 2, 8};
  datamunge_stats_LmSpecificationModel m = {{6, 1, ones, NULL, NULL, NULL}, resid, NULL, response, fitted};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  long double scaled[6];
  long double* aug = NULL;

  CHECK_OK(datamunge_stats_lm_scaled_working_residuals(&m, scaled));
  CHECK_NEAR((double)scaled[5], 1, 0);
  CHECK_NEAR((double)scaled[0], -0.4, 1e-18);
  {
    const double zero[6] = {0, 0, 0, 0, 0, 0};
    datamunge_stats_LmSpecificationModel z = m;
    z.residuals = zero;
    CHECK_STATUS(datamunge_stats_lm_scaled_working_residuals(&z, scaled), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "LM specification test: residuals are numerically zero or nonfinite");
  }

  CHECK_OK(datamunge_stats_lm_augmented_working_design(&m, 2, &aug));
  CHECK((double)aug[0] == 1 && (double)aug[1] == 0 && (double)aug[2] == 0 && (double)aug[3] == 1);
  datamunge_free(aug);

  /* Breusch-Godfrey LM form: statistic = n R^2 with one lag. */
  CHECK_OK(datamunge_stats_lm_breusch_godfrey(&m, 1, 0, &r));
  CHECK_NEAR(r.parameter1, 1, 0);
  CHECK_NEAR(r.statistic, 6 * r.estimate1, 1e-13);
  CHECK(r.p_value > 0 && r.p_value <= 1);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK_STR(r.method, "Breusch-Godfrey LM test");
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_OK(datamunge_stats_lm_breusch_godfrey(&m, 2, 1, &r));
  CHECK_NEAR(r.parameter1, 2, 0);
  CHECK_NEAR(r.parameter2, 3, 0);
  CHECK_STR(r.method, "Breusch-Godfrey F test");
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_STATUS(datamunge_stats_lm_breusch_godfrey(&m, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM Breusch-Godfrey: lag must be positive and less than the fitted row count");
  CHECK_STATUS(datamunge_stats_lm_breusch_godfrey(&m, 5, 0, &r), DATAMUNGE_DOMAIN_ERROR);

  /* Breusch-Pagan against a linear variance predictor. */
  {
    const double z[6] = {0, 1, 2, 3, 4, 5};
    CHECK_OK(datamunge_stats_lm_breusch_pagan(&m, z, 6, 1, 1, &r));
    CHECK_NEAR(r.parameter1, 1, 0);
    CHECK_NEAR(r.statistic, 6 * r.estimate1, 1e-13);
    CHECK_STR(r.method, "Studentized Breusch-Pagan test");
    datamunge_stats_HypothesisTestResult_clear(&r);
    CHECK_OK(datamunge_stats_lm_breusch_pagan(&m, z, 6, 1, 0, &r));
    CHECK_STR(r.method, "Gaussian Breusch-Pagan test");
    datamunge_stats_HypothesisTestResult_clear(&r);
    CHECK_OK(datamunge_stats_lm_white_heteroscedasticity(&m, z, 6, 1, &r));
    CHECK_NEAR(r.parameter1, 2, 0);
    CHECK_STR(r.method, "White heteroscedasticity test");
    datamunge_stats_HypothesisTestResult_clear(&r);
    CHECK_STATUS(datamunge_stats_lm_breusch_pagan(&m, z, 5, 1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM variance test: predictors must be finite and align with fitted rows");
  }
  {
    const double c[6] = {2, 2, 2, 2, 2, 2};
    CHECK_STATUS(datamunge_stats_lm_breusch_pagan(&m, c, 6, 1, 1, &r), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "LM variance test: auxiliary regression has undefined inference");
  }

  /* RESET: invalid powers and constant fitted values. */
  {
    const unsigned dup[2] = {2, 2}, one[1] = {1}, two[1] = {2};
    CHECK_STATUS(datamunge_stats_lm_ramsey_reset(&m, dup, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM RESET: specify distinct powers of at least two");
    CHECK_STATUS(datamunge_stats_lm_ramsey_reset(&m, one, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_lm_ramsey_reset(&m, two, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
    /* A power of a constant fitted value is collinear with the intercept. */
    CHECK_STATUS(datamunge_stats_lm_ramsey_reset(&m, two, 1, &r), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "LM RESET: additional terms must add rank and leave residual degrees of freedom");
  }

  /* Durbin-Watson on a rank-0 model with residuals (1, 0, 0): statistic 1. */
  {
    const double e3[3] = {1, 0, 0}, f3[3] = {0, 0, 0}, y3[3] = {1, 0, 0};
    datamunge_stats_LmSpecificationModel m3 = {{3, 0, f3, NULL, NULL, NULL}, e3, NULL, y3, f3};
    datamunge_random_SplitMix64 engine;
    datamunge_random_Source source;
    datamunge_random_SplitMix64_seed(&engine, 731);
    source = datamunge_random_SplitMix64_source(&engine);
    CHECK_OK(datamunge_stats_lm_durbin_watson(&m3, &source, 999, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
    CHECK_NEAR(r.statistic, 1, 1e-15);
    CHECK_NEAR(r.parameter1, 999, 0);
    CHECK(r.p_value > 0 && r.p_value <= 1);
    CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED);
    datamunge_stats_HypothesisTestResult_clear(&r);
    CHECK_STATUS(datamunge_stats_lm_durbin_watson(&m3, &source, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM Durbin-Watson: invalid simulation count or alternative");
    /* The fitted intercept model has a usable residual space of dimension 5. */
    CHECK_OK(datamunge_stats_lm_durbin_watson(&m, &source, 10, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
    CHECK(r.statistic > 0);
    datamunge_stats_HypothesisTestResult_clear(&r);
  }
  return check_finish();
}
