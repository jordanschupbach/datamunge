/** @file survey_glm_test.c
 *  @brief C tests for design-based GLMs. */
#include <datamunge/stats/survey_glm.h>

#include "../check.h"

int main(void) {
  /* Gaussian with equal weights: coefficients equal ordinary least squares (y = 1 + 2x + e). */
  double x[16], y[8], w[8];
  const double noise[] = {0.1, -0.2, 0.05, 0.1, -0.1, 0.2, -0.05, -0.1};
  for (int i = 0; i < 8; ++i) {
    x[2 * i] = 1;
    x[2 * i + 1] = i;
    y[i] = 1 + 2 * i + noise[i];
    w[i] = 3;
  }
  datamunge_stats_SurveyDesign d = {w, 8, NULL, 0, NULL, 0, NULL, 0, DATAMUNGE_STATS_LONELY_PSU_FAIL, 0.95};
  datamunge_stats_SurveyGlmFit fit;
  CHECK_OK(datamunge_stats_fit_survey_glm(&d, datamunge_cmat_f64_of(x, 8, 2), y, 8, NULL, &fit));
  CHECK(fit.p == 2 && fit.n == 8 && fit.converged && fit.iterations == 1);
  CHECK_NEAR(fit.coefficients[1], 2, 0.05);
  CHECK_NEAR(fit.df_residual, 7 + 1 - 2, 0);
  CHECK(fit.standard_errors[1] > 0 && fit.lower[1] < 2 && 2 < fit.upper[1]);
  CHECK_NEAR(fit.covariance[1], fit.covariance[2], 1e-15);
  CHECK(fit.p_values[1] < 1e-6);
  datamunge_stats_SurveyGlmWald wald;
  const size_t idx[] = {1};
  CHECK_OK(datamunge_stats_survey_glm_wald_test(fit.coefficients, 2, datamunge_cmat_f64_of(fit.covariance, 2, 2),
                                                fit.df_residual, idx, 1, &wald));
  CHECK_NEAR(wald.chi_square, fit.t_values[1] * fit.t_values[1], 1e-9 * wald.chi_square);
  CHECK(wald.df1 == 1 && wald.df2 == fit.df_residual);
  const size_t dup[] = {1, 1};
  CHECK_STATUS(datamunge_stats_survey_glm_wald_test(fit.coefficients, 2, datamunge_cmat_f64_of(fit.covariance, 2, 2),
                                                    fit.df_residual, dup, 2, &wald),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey_glm_wald_test: indices must be distinct and in range");
  datamunge_stats_SurveyGlmFit_clear(&fit);
  CHECK(fit.coefficients == NULL);

  /* Poisson and binomial converge by IRLS. */
  const double counts[] = {0, 1, 1, 2, 3, 5, 8, 13};
  datamunge_stats_SurveyGlmOptions o = datamunge_stats_SurveyGlmOptions_default();
  o.family = DATAMUNGE_STATS_SURVEY_GLM_POISSON;
  CHECK_OK(datamunge_stats_fit_survey_glm(&d, datamunge_cmat_f64_of(x, 8, 2), counts, 8, &o, &fit));
  CHECK(fit.converged && fit.coefficients[1] > 0 && fit.fitted[7] > fit.fitted[0]);
  datamunge_stats_SurveyGlmFit_clear(&fit);
  const double bin[] = {0, 0, 1, 0, 1, 0, 1, 1};
  o.family = DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL;
  CHECK_OK(datamunge_stats_fit_survey_glm(&d, datamunge_cmat_f64_of(x, 8, 2), bin, 8, &o, &fit));
  CHECK(fit.converged && fit.fitted[0] > 0 && fit.fitted[0] < 1);
  datamunge_stats_SurveyGlmFit_clear(&fit);
  CHECK_STATUS(datamunge_stats_fit_survey_glm(&d, datamunge_cmat_f64_of(x, 8, 2), counts, 8, &o, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_survey_glm: responses must be finite and in the family's support");
  return check_finish();
}
