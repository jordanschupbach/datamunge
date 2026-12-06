/** @file balance_test.c
 *  @brief Native balance diagnostics and sandwich treatment contrasts.
 */
#include "../check.h"

#include <datamunge/causal/balance.h>

/** @brief Checks binary and continuous balance, ties, and reversed column stride. */
static void covariate_diagnostics(void) {
  const int32_t a[] = {1, 1, 0, 0};
  const double x[] = {1, 0, 3, 1, 1, 0, 5, 1};
  const double w[] = {1, 2, 1, 1};
  datamunge_causal_CovariateBalance balance = {0};
  CHECK_OK(datamunge_causal_covariate_balance(datamunge_cvec_i32_of(a, 4),
      (datamunge_cmat_f64){x + 1, 4, 2, 2, -1}, datamunge_cvec_f64_of(w, 4),
      (datamunge_cvec_f64){0}, &balance));
  CHECK(balance.size == 2);
  if (balance.size == 2) {
    CHECK_NEAR(balance.treated_mean[0], 2.0 / 3.0, 1e-15);
    CHECK_NEAR(balance.standardized_difference[0], 1.0 / 3.0, 1e-15);
    CHECK(isnan(balance.variance_ratio[0]));
    CHECK_NEAR(balance.ecdf_max[0], 1.0 / 6.0, 1e-15);
    CHECK_NEAR(balance.variance_ratio[1], 0.25, 1e-15);
    CHECK_NEAR(balance.ecdf_max[1], 0.5, 1e-15);
  }
  datamunge_causal_CovariateBalance_clear(&balance);
}

/** @brief Checks HC0, clustered standard errors and zero-weight exclusions. */
static void treatment_contrasts(void) {
  const int32_t a[] = {1, 1, 1, 0, 0, 0, 99};
  const double y[] = {2, 3, 5, 1, 1, 3, NAN};
  const double w[] = {1, 1, 1, 1, 1, 1, 0};
  const size_t clusters[] = {0, 1, 2, 0, 1, 2, SIZE_MAX};
  const datamunge_cvec_i32 treatment = datamunge_cvec_i32_of(a, 7);
  const datamunge_cvec_f64 outcome = datamunge_cvec_f64_of(y, 7), weights = datamunge_cvec_f64_of(w, 7);
  datamunge_causal_MatchedEffect effect = {0};
  CHECK_OK(datamunge_causal_weighted_contrast(outcome, treatment, weights, (datamunge_cvec_sz){0}, 0, 0.95, &effect));
  CHECK_NEAR(effect.estimate, 5.0 / 3.0, 1e-14);
  CHECK_NEAR(effect.standard_error, sqrt(22.0 / 27.0), 1e-14);
  CHECK(effect.df == 4 && effect.lower < effect.estimate && effect.upper > effect.estimate);
  CHECK_OK(datamunge_causal_weighted_contrast(outcome, treatment, weights, datamunge_cvec_sz_of(clusters, 7),
      1, 0.95, &effect));
  CHECK_NEAR(effect.standard_error, sqrt(5.0 / 36.0), 1e-14);
  CHECK_STATUS(datamunge_causal_weighted_contrast(outcome, treatment, weights,
      (datamunge_cvec_sz){clusters + 6, 7, 0}, 1, 0.95, &effect), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "effect: weighted unit without a cluster");
}

int main(void) {
  covariate_diagnostics();
  treatment_contrasts();
  return check_finish();
}
