/** @file msm_test.c
 *  @brief Risk-set weights and clustered outcome inference through the native C API.
 */
#include "../check.h"
#include <datamunge/causal/msm.h>

/** @brief Checks cumulative, stabilized and truncated weights with post-event rows excluded. */
static void longitudinal(void) {
  const size_t ids[] = {1, 9, 1, 9, 1, 9, 2, 9, 2, 9, 2, 9, 2};
  const int32_t events[] = {0, 0, 1, 0, 0, 1, 0};
  const double x[] = {0, 1, 0, 1, 0, 1, 0};
  const datamunge_cvec_sz id = {ids, 7, 2};
  const datamunge_causal_LongitudinalWeightModel model = {datamunge_cvec_i32_of(events, 7),
      (datamunge_cmat_f64){0}, datamunge_cmat_f64_of(x, 7, 1)};
  datamunge_causal_LongitudinalWeights weights = {0};
  datamunge_causal_LongitudinalWeightOptions options = datamunge_causal_LongitudinalWeightOptions_default();
  options.truncation = .10;
  CHECK_OK(datamunge_causal_longitudinal_weights(id, model, &options, &weights));
  if (weights.weights) {
    CHECK(weights.size == 7 && weights.numerator_count == 1 && weights.denominator_count == 2);
    CHECK(!weights.at_risk[6] && weights.at_risk[5]);
    CHECK(isnan(weights.numerator_probability[6]) && isnan(weights.denominator_probability[6]));
    CHECK_NEAR(weights.weights[6], weights.weights[5], 0);
    CHECK_NEAR(weights.numerator_probability[0], 1.0 / 3.0, 1e-10);
    CHECK_NEAR(weights.denominator_probability[2], 1.0 / 3.0, 1e-10);
    CHECK_NEAR(weights.weights[3], (1 - weights.numerator_probability[3]) /
                                 (1 - weights.denominator_probability[3]), 0);
    CHECK(weights.truncated[4] <= weights.max && weights.truncated[4] >= weights.min);
  }
  datamunge_causal_LongitudinalWeights_clear(&weights);
  CHECK(!weights.weights && !weights.at_risk && !weights.denominator_coefficients);

  options.risk_set = DATAMUNGE_CAUSAL_WEIGHT_ALL_ROWS;
  options.stabilized = 0;
  CHECK_OK(datamunge_causal_longitudinal_weights(id, model, &options, &weights));
  if (weights.weights) {
    CHECK(weights.at_risk[6] && weights.numerator_count == 0 && !weights.numerator_coefficients);
    CHECK_NEAR(weights.numerator_probability[6], 1, 0);
    CHECK_NEAR(weights.weights[6], weights.weights[5] * (1 / (1 - weights.denominator_probability[6])), 0);
  }
  datamunge_causal_LongitudinalWeights_clear(&weights);

  const size_t fragmented[] = {9, 8, 9, 2, 2, 2, 2};
  CHECK_STATUS(datamunge_causal_longitudinal_weights(datamunge_cvec_sz_of(fragmented, 7), model, NULL, &weights),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "longitudinal_weights: each individual's rows must be contiguous");
}

/** @brief Checks a closed-form linear outcome model and individual-clustered covariance. */
static void outcome_model(void) {
  const double y[] = {1, 2, 3, 3, 4, 5}, a[] = {0, 0, 0, 1, 1, 1}, w = 1;
  const size_t ids[] = {SIZE_MAX, 2, 7, 0, 9, 1};
  const datamunge_cvec_f64 outcome = datamunge_cvec_f64_of(y, 6);
  const datamunge_cvec_f64 weights = {&w, 6, 0};
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(a, 6, 1);
  datamunge_causal_MsmFit fit = {0};
  CHECK_OK(datamunge_causal_fit_marginal_structural_model(outcome, design, weights, datamunge_cvec_sz_of(ids, 6),
      DATAMUNGE_CAUSAL_MSM_LINEAR, .95, &fit));
  CHECK(fit.converged && fit.clusters == 6 && fit.size == 2 && fit.iterations == 1);
  if (fit.coefficients) {
    CHECK_NEAR(fit.coefficients[0], 2, 1e-14);
    CHECK_NEAR(fit.coefficients[1], 2, 1e-14);
    CHECK_NEAR(fit.covariance[0], 4.0 / 15.0, 1e-14);
    CHECK_NEAR(fit.covariance[1], -4.0 / 15.0, 1e-14);
    CHECK_NEAR(fit.standard_errors[1], sqrt(8.0 / 15.0), 1e-14);
    CHECK(fit.lower[1] < fit.coefficients[1] && fit.upper[1] > fit.coefficients[1]);
  }
  datamunge_causal_MsmFit_clear(&fit);
  CHECK_STATUS(datamunge_causal_fit_marginal_structural_model(outcome, design, weights, (datamunge_cvec_sz){ids, 6, 0},
      DATAMUNGE_CAUSAL_MSM_LINEAR, .95, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_marginal_structural_model: need at least two individuals");
  CHECK_STATUS(datamunge_causal_fit_marginal_structural_model(outcome, design, weights, datamunge_cvec_sz_of(ids, 6),
      DATAMUNGE_CAUSAL_MSM_LOGISTIC, .95, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_marginal_structural_model: logistic outcomes must be 0 or 1");
}

/** @brief Checks type-7 truncation with ties and contiguous blocks out of id order. */
static void truncation(void) {
  const size_t id[] = {2, 2, 1, 1, 7, 7, 7, 7};
  const int32_t events[] = {0, 1, 1, 0, 0, 1, 0, 1};
  const datamunge_causal_LongitudinalWeightModel model = {datamunge_cvec_i32_of(events, 8),
      (datamunge_cmat_f64){0}, (datamunge_cmat_f64){.rows = 8}};
  const datamunge_causal_LongitudinalWeightOptions options = {DATAMUNGE_CAUSAL_WEIGHT_ALL_ROWS, 0, .2};
  datamunge_causal_LongitudinalWeights weights = {0};
  CHECK_OK(datamunge_causal_longitudinal_weights(datamunge_cvec_sz_of(id, 8), model, &options, &weights));
  if (weights.weights) {
    CHECK_NEAR(weights.weights[7], 16, 0);
    CHECK_NEAR(weights.truncated[7], 6.4, 1e-14);
    CHECK_NEAR(weights.truncated[6], 6.4, 1e-14);
    CHECK_NEAR(weights.truncated[5], 4, 0);
    CHECK_NEAR(weights.truncated[4], 2, 0);
  }
  datamunge_causal_LongitudinalWeights_clear(&weights);
}

int main(void) {
  longitudinal();
  outcome_model();
  truncation();
  return check_finish();
}
