/** @file weighting_test.c
 *  @brief Native entropy balancing and adjusted weighted effect fixtures.
 */
#include "../check.h"

#include <datamunge/causal/weighting.h>

/** @brief Checks mean and second-moment balance, including strided base weights and ATE. */
static void entropy_balancing(void) {
  const int32_t a[] = {1, 1, 1, 1, 0, 0, 0, 0};
  const double x[] = {0.1, 0.9, 1.4, 2.2, 0.0, 0.5, 1.1, 1.8};
  const double q[] = {1, -1, 2, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 2};
  const datamunge_cvec_i32 treatment = datamunge_cvec_i32_of(a, 8);
  const datamunge_cmat_f64 covariates = datamunge_cmat_f64_of(x, 8, 1);
  datamunge_causal_EntropyBalanceOptions options = datamunge_causal_EntropyBalanceOptions_default();
  CHECK(options.estimand == DATAMUNGE_CAUSAL_WEIGHTING_ATT);
  CHECK(options.moments == 1);
  CHECK(options.max_iterations == 200);
  options.moments = 2;
  options.base_weights = (datamunge_cvec_f64){q, 8, 2};
  datamunge_causal_EntropyBalanceResult fit = {0};

  for (int estimand = DATAMUNGE_CAUSAL_WEIGHTING_ATT; estimand <= DATAMUNGE_CAUSAL_WEIGHTING_ATE; ++estimand) {
    options.estimand = (datamunge_causal_WeightingEstimand)estimand;
    CHECK_OK(datamunge_causal_entropy_balance(treatment, covariates, &options, &fit));
    CHECK(fit.size == 8);
    CHECK(fit.converged);
    if (!fit.weights) continue;
    double total[2] = {0}, mean[2] = {0}, second[2] = {0};
    for (size_t i = 0; i < 8; ++i) {
      total[a[i]] += fit.weights[i];
      mean[a[i]] += fit.weights[i] * x[i];
      second[a[i]] += fit.weights[i] * x[i] * x[i];
    }
    CHECK_NEAR(total[0], 5, 1e-8);
    CHECK_NEAR(total[1], 5, 1e-8);
    CHECK_NEAR(mean[0] / total[0], mean[1] / total[1], 1e-8);
    CHECK_NEAR(second[0] / total[0], second[1] / total[1], 1e-8);
    CHECK(fit.effective_sample_size[0] <= 4);
    CHECK(fit.max_weight_share > 0.25);
    CHECK_NEAR(fit.after.standardized_difference[0], 0, 1e-8);
    datamunge_causal_EntropyBalanceResult_clear(&fit);
    CHECK(fit.weights == NULL && fit.after.treated_mean == NULL);
  }

  options.base_weights = (datamunge_cvec_f64){q + 1, 8, 0};
  CHECK_STATUS(datamunge_causal_entropy_balance(treatment, covariates, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(fit.weights == NULL);
  options.moments = 3;
  CHECK_STATUS(datamunge_causal_entropy_balance(treatment, covariates, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "entropy_balance: moments must be 1 or 2");

  const double far[] = {5, 6, 0, 1};
  CHECK_OK(datamunge_causal_entropy_balance(datamunge_cvec_i32_of(a + 2, 4),
      datamunge_cmat_f64_of(far, 4, 1), NULL, &fit));
  CHECK(!fit.converged);
  datamunge_causal_EntropyBalanceResult_clear(&fit);
}

/** @brief Checks adjusted effects and zero-weight exclusions. */
static void adjusted_contrast(void) {
  const int32_t a[] = {1, 1, 1, 0, 0, 0, 99};
  const double y[] = {2, 3, 5, 1, 1, 3, NAN};
  const double x[] = {1, 2, 3, 1, 2, 3, 100};
  const double w[] = {1, 1, 1, 1, 1, 1, 0};
  const datamunge_cvec_i32 treatment = datamunge_cvec_i32_of(a, 7);
  const datamunge_cvec_f64 outcome = datamunge_cvec_f64_of(y, 7), weights = datamunge_cvec_f64_of(w, 7);
  const datamunge_cmat_f64 covariates = datamunge_cmat_f64_of(x, 7, 1);
  datamunge_causal_MatchedEffect effect = {0};
  CHECK_OK(datamunge_causal_weighted_effect_adjusted(outcome, treatment, weights, covariates, 0.95, &effect));
  CHECK_NEAR(effect.estimate, 5.0 / 3.0, 1e-14);
  CHECK_NEAR(effect.standard_error, sqrt(13.0 / 108.0), 1e-14);
  CHECK(effect.df == 3);
  CHECK_STATUS(datamunge_causal_weighted_effect_adjusted(outcome, treatment, weights,
      (datamunge_cmat_f64){x, 7, 1, 0, 1}, 0.95, &effect), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "weighted_effect: rank-deficient weighted design");
}

int main(void) {
  entropy_balancing();
  adjusted_contrast();
  return check_finish();
}
