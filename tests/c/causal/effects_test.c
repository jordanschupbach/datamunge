/** @file effects_test.c
 *  @brief Native binary, panel and instrumental-variable effect fixtures.
 */
#include "../check.h"
#include <datamunge/causal/effects.h>

int main(void) {
  const int32_t a[] = {1, 0, 1, 0};
  const double y[] = {9, 4, 5, 2}, e[] = {.75, .75, .25, .25};
  const double m0[] = {3, 3, 1, 1}, m1[] = {8, 8, 4, 4};
  const datamunge_cvec_i32 treatment = {a + 3, 4, -1};
  datamunge_causal_BinaryATE fit;
  CHECK_OK(datamunge_causal_binary_ate((datamunge_cvec_f64){y+3,4,-1}, treatment, (datamunge_cvec_f64){e+3,4,-1},
      (datamunge_cvec_f64){m0+3,4,-1}, (datamunge_cvec_f64){m1+3,4,-1}, &fit));
  CHECK_NEAR(fit.difference_in_means, 4, 0);
  CHECK_NEAR(fit.g_computation, 4, 0);
  CHECK_NEAR(fit.ipw, 2.5, 0);
  CHECK_NEAR(fit.aipw, 4, 0);
  CHECK(fit.min_propensity == .25 && fit.max_propensity == .75);
  const double zero = 0;
  CHECK_STATUS(datamunge_causal_binary_ate(datamunge_cvec_f64_of(y, 4), treatment, (datamunge_cvec_f64){&zero,4,0},
      datamunge_cvec_f64_of(m0,4), datamunge_cvec_f64_of(m1,4), &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Propensities must lie strictly between zero and one");

  const double response[] = {-1, -1, -1, 1, 1, 3, 3, 3};
  const int32_t assignment[] = {0, 0, 0, 1, 0, 1, 1, 1};
  const double adjustment[] = {-1, -1, -1, -1, 1, 1, 1, 1};
  CHECK_OK(datamunge_causal_fit_binary_ate(datamunge_cvec_f64_of(response,8), datamunge_cvec_i32_of(assignment,8),
      datamunge_cmat_f64_of(adjustment,8,1), &fit));
  CHECK_NEAR(fit.difference_in_means, 3, 1e-12);
  CHECK_NEAR(fit.g_computation, 2, 1e-12);
  CHECK_NEAR(fit.aipw, 2, 1e-12);
  CHECK_NEAR(fit.ipw, 2, 1e-7);
  CHECK_NEAR(fit.min_propensity, .25, 1e-7);
  CHECK_NEAR(fit.max_propensity, .75, 1e-7);
  CHECK_OK(datamunge_causal_fit_binary_ate(datamunge_cvec_f64_of(response,8), datamunge_cvec_i32_of(assignment,8),
      (datamunge_cmat_f64){0}, &fit));
  CHECK_NEAR(fit.aipw, 3, 1e-12);
  CHECK_NEAR(fit.min_propensity, .5, 0);

  const double before[] = {0, 4, 3, 8}, after[] = {1, 7, 4, 11};
  double effect;
  CHECK_OK(datamunge_causal_difference_in_differences(datamunge_cvec_f64_of(before,4), datamunge_cvec_f64_of(after,4),
      treatment, &effect));
  CHECK_NEAR(effect, 2, 0);

  const double outcome[] = {1, 3, 3, 7}, exposure[] = {0, 1, 1, 3}, instruments[] = {0, 0, 1, 1};
  datamunge_causal_InstrumentalEffect instrumented;
  CHECK_OK(datamunge_causal_two_stage_least_squares(datamunge_cvec_f64_of(outcome,4), datamunge_cvec_f64_of(exposure,4),
      datamunge_cmat_f64_of(instruments,4,1), (datamunge_cmat_f64){0}, &instrumented));
  CHECK_NEAR(instrumented.effect, 2, 1e-12);
  CHECK_NEAR(instrumented.first_stage_f, 1.8, 1e-12);
  CHECK_STATUS(datamunge_causal_two_stage_least_squares(datamunge_cvec_f64_of(outcome,4), datamunge_cvec_f64_of(exposure,4),
      (datamunge_cmat_f64){instruments,4,1,0,0}, (datamunge_cmat_f64){0}, &instrumented), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Rank-deficient effect regression");
  return check_finish();
}
