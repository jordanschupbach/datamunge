/** @file aipw_test.c
 *  @brief Native cross-fitting, sparse folds, callback failures and targeted inference.
 */
#include "../check.h"
#include <datamunge/causal/causal.h>

/** @brief Tracks callbacks issued by a two-fold fit. */
typedef struct Calls {
  size_t propensity; /**< Treatment learner calls. */
  size_t outcome;    /**< Outcome learner calls. */
} Calls;

/** @brief Returns deliberately extreme probabilities for clipping tests.
 *  @param train Training covariates.
 *  @param a Training arm labels.
 *  @param test Test covariates.
 *  @param out Receives one probability per test row.
 *  @param context Borrowed Calls.
 *  @return DATAMUNGE_OK. */
static datamunge_status extreme_propensity(datamunge_cmat_f64 train, datamunge_cvec_i32 a,
    datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) {
  ++((Calls*)context)->propensity;
  CHECK(train.rows == 4 && a.size == 4 && test.rows == 4);
  for (size_t i = 0; i < test.rows; ++i)
    *datamunge_vec_f64_at(out, i) = datamunge_cmat_f64_get(test, i, 0) < 2 ? .1 : .9;
  return DATAMUNGE_OK;
}

/** @brief Predicts outcome as test x plus the intercept inferred from the training arm.
 *  @param train Training covariates.
 *  @param y Training outcomes.
 *  @param test Test covariates.
 *  @param out Receives predictions.
 *  @param context Borrowed Calls.
 *  @return DATAMUNGE_OK. */
static datamunge_status linear_prediction(datamunge_cmat_f64 train, datamunge_cvec_f64 y,
    datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) {
  ++((Calls*)context)->outcome;
  CHECK(train.rows == 2 && y.size == 2 && test.rows == 4);
  const double intercept = datamunge_cvec_f64_get(y, 0) - datamunge_cmat_f64_get(train, 0, 0);
  for (size_t i = 0; i < test.rows; ++i)
    *datamunge_vec_f64_at(out, i) = intercept + datamunge_cmat_f64_get(test, i, 0);
  return DATAMUNGE_OK;
}

/** @brief Returns a caller-chosen failure without predictions. */
static datamunge_status fail_callback(datamunge_cmat_f64 train, datamunge_cvec_i32 a,
    datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) {
  (void)train;
  (void)a;
  (void)test;
  (void)out;
  (void)context;
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "learner stopped");
}

/** @brief Simulates an incomplete prediction, leaving unwritten slots. */
static datamunge_status partial_prediction(datamunge_cmat_f64 train, datamunge_cvec_i32 a,
    datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) {
  (void)train;
  (void)a;
  (void)test;
  (void)context;
  *datamunge_vec_f64_at(out, 0) = .5;
  return DATAMUNGE_OK;
}

int main(void) {
  const double x_data[] = {0, 1, 2, 3, 0, 1, 2, 3}, y_data[] = {0, 1, 4, 5, 0, 3, 2, 5};
  const int32_t a_data[] = {0, 0, 1, 1, 0, 1, 0, 1};
  const size_t folds[] = {2, 2, 2, 2, SIZE_MAX - 1, SIZE_MAX - 1, SIZE_MAX - 1, SIZE_MAX - 1};
  const datamunge_cvec_i32 a = datamunge_cvec_i32_of(a_data, 8);
  const datamunge_cvec_f64 y = datamunge_cvec_f64_of(y_data, 8);
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(x_data, 8, 1);
  datamunge_causal_AipwOptions options = datamunge_causal_AipwOptions_default();
  options.nuisance.folds = 1;
  datamunge_causal_AipwResult fit = {0};
  CHECK_OK(datamunge_causal_cross_fitted_aipw(y, a, x, &options, &fit));
  CHECK_NEAR(fit.ate, 2, 1e-12);
  if (fit.fold_ids)
    for (size_t i = 0; i < 8; ++i) CHECK(fit.fold_ids[i] == 0);
  datamunge_causal_AipwResult_clear(&fit);
  CHECK(!fit.propensity && !fit.fold_ids && !fit.control_prediction);

  Calls calls = {0};
  options.nuisance.fold_ids = datamunge_cvec_sz_of(folds, 8);
  options.nuisance.propensity = extreme_propensity;
  options.nuisance.propensity_context = &calls;
  options.nuisance.outcome = linear_prediction;
  options.nuisance.outcome_context = &calls;
  options.propensity_bound = .25;
  CHECK_OK(datamunge_causal_cross_fitted_aipw(y, a, x, &options, &fit));
  CHECK(calls.propensity == 2 && calls.outcome == 4);
  CHECK(fit.size == 8 && fit.clipped == 8);
  CHECK_NEAR(fit.ate, 2, 0);
  if (fit.propensity) {
    CHECK_NEAR(fit.propensity[0], .25, 0);
    CHECK_NEAR(fit.propensity[2], .75, 0);
    CHECK_NEAR(fit.control_prediction[2], 2, 0);
    CHECK_NEAR(fit.treated_prediction[2], 4, 0);
    CHECK(fit.fold_ids[3] == 2 && fit.fold_ids[4] == SIZE_MAX - 1);
  }
  datamunge_causal_AipwResult_clear(&fit);

  datamunge_causal_TmleOptions targeted = datamunge_causal_TmleOptions_default();
  targeted.nuisance = options.nuisance;
  targeted.has_outcome_range = 1;
  targeted.outcome_min = -1;
  targeted.outcome_max = 6;
  datamunge_causal_TmleResult tmle = {0};
  CHECK_OK(datamunge_causal_targeted_mle(y, a, x, &targeted, &tmle));
  CHECK(tmle.converged);
  CHECK_NEAR(tmle.ate, 2, 1e-12);
  CHECK_NEAR(tmle.initial_ate, 2, 1e-12);
  CHECK_NEAR(tmle.epsilon[0], 0, 1e-12);
  CHECK_NEAR(tmle.epsilon[1], 0, 1e-12);
  datamunge_causal_TmleResult_clear(&tmle);
  CHECK(!tmle.propensity && !tmle.fold_ids);
  targeted.outcome_max = 3;
  CHECK_STATUS(datamunge_causal_targeted_mle(y, a, x, &targeted, &tmle), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "targeted_mle: outcome_range must contain every outcome");

  options.nuisance.propensity = fail_callback;
  CHECK_STATUS(datamunge_causal_cross_fitted_aipw(y, a, x, &options, &fit), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "learner stopped");
  CHECK(!fit.propensity && !fit.fold_ids);
  options.nuisance.propensity = partial_prediction;
  CHECK_STATUS(datamunge_causal_cross_fitted_aipw(y, a, x, &options, &fit), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "cross_fitted_aipw: a learner returned the wrong number of predictions or non-finite values");
  return check_finish();
}
