/** @file aipw.c
 *  @brief Native cross-fitting, augmented weighting and targeted fluctuation.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/aipw.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/glm.h>

#include "balance_impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Allocation failure while preparing a nuisance fit or effect.
 *  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "causal estimator: allocation failed");
}

/** @brief Rejects an incomplete or nonfinite learner output.
 *  @return DATAMUNGE_RUNTIME_ERROR. */
static datamunge_status bad_prediction(void) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
      "cross_fitted_aipw: a learner returned the wrong number of predictions or non-finite values");
}

/** @brief Builds a contiguous row-major design with a leading intercept.
 *  @param x Covariates, which may have zero columns.
 *  @param n Number of design rows.
 *  @param out Receives an allocated design.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
static datamunge_status design_with_intercept(datamunge_cmat_f64 x, size_t n, double** out) {
  if (n && x.cols && !x.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: missing covariate data");
  if (x.cols >= PTRDIFF_MAX || n > (SIZE_MAX - 1) / (x.cols + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "causal estimator: design too large");
  const size_t p = x.cols + 1;
  double* design = datamunge_calloc(n * p, sizeof(double));
  if (!design) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    design[i * p] = 1;
    for (size_t j = 1; j < p; ++j) design[i * p + j] = datamunge_cmat_f64_get(x, i, j - 1);
  }
  *out = design;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_logistic_propensity_learner(datamunge_cmat_f64 train_x,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction) {
  if (train_x.cols != test_x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "logistic_propensity_learner: train and test covariates differ in width");
  const size_t n = treatment.size;
  if (train_x.cols && train_x.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame::add_column column length mismatch");
  if (!n) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "DesignInfo::build_matrix: no complete rows remain after dropping missing values");
  if (!treatment.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "logistic_propensity_learner: missing treatment data");
  const size_t p = train_x.cols + 1;
  double* train = NULL;
  DATAMUNGE_TRY(design_with_intercept(train_x, n, &train));
  double* y = datamunge_calloc(n, sizeof(double));
  double* test = NULL;
  datamunge_stats_GLMResult fit = {0};
  datamunge_status status;
  if (!y) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) y[i] = datamunge_cvec_i32_get(treatment, i);
  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
  options.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  status = datamunge_stats_glm_fit(datamunge_cmat_f64_of(train, n, p), datamunge_cvec_f64_of(y, n),
      (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, &options, &fit);
  if (status != DATAMUNGE_OK) goto done;
  if (!fit.converged || fit.boundary) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
        "logistic_propensity_learner: logistic fit did not converge or separates the groups");
    goto done;
  }
  if (!test_x.cols || !test_x.rows) {
    // The formula-based prediction path inferred the row count from the test columns.
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "DesignInfo::build_matrix: no complete rows remain after dropping missing values");
    goto done;
  }
  status = design_with_intercept(test_x, test_x.rows, &test);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_stats_glm_predict(datamunge_cmat_f64_of(test, test_x.rows, p),
      datamunge_cvec_f64_of(fit.coefficients, p), options.family, options.link, prediction, NULL);
done:
  datamunge_stats_GLMResult_clear(&fit);
  datamunge_free(test);
  datamunge_free(y);
  datamunge_free(train);
  return status;
}

datamunge_status datamunge_causal_linear_outcome_learner(datamunge_cmat_f64 train_x,
    datamunge_cvec_f64 outcome, datamunge_cmat_f64 test_x, datamunge_vec_f64 prediction) {
  const size_t n = train_x.rows, p = train_x.cols + 1;
  if (outcome.size != n || test_x.cols != train_x.cols || prediction.size != test_x.rows ||
      (n && !outcome.data) || (test_x.rows && (!prediction.data || (test_x.cols && !test_x.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear_outcome_learner: dimension mismatch");
  if (n < p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least_squares: X has fewer rows than columns");
  double* design = NULL;
  DATAMUNGE_TRY(design_with_intercept(train_x, n, &design));
  double* beta = datamunge_calloc(p, sizeof(double));
  double* residual = datamunge_calloc(n, sizeof(double));
  datamunge_status status;
  if (!beta || !residual) {
    status = no_memory();
    goto done;
  }
  size_t rank;
  double norm;
  status = datamunge_linalg_least_squares_f64(datamunge_cmat_f64_of(design, n, p), outcome,
      DATAMUNGE_LINALG_LEAST_SQUARES_SVD, beta, residual, &norm, &rank);
  if (status != DATAMUNGE_OK) goto done;
  if (rank != p) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "linear_outcome_learner: rank-deficient training design");
    goto done;
  }
  for (size_t i = 0; i < test_x.rows; ++i) {
    double mean = beta[0];
    for (size_t j = 1; j < p; ++j) mean += beta[j] * datamunge_cmat_f64_get(test_x, i, j - 1);
    *datamunge_vec_f64_at(prediction, i) = mean;
  }
done:
  datamunge_free(residual);
  datamunge_free(beta);
  datamunge_free(design);
  return status;
}

/** @brief Private owned cross-fitting results, before propensity clipping.
 *  Only control owns an allocation for the two arm prediction arrays. */
typedef struct Nuisances {
  double* propensity; /**< Out-of-fold treatment probabilities. */
  double* control;    /**< Outcome predictions under control. */
  double* treated;    /**< Outcome predictions under treatment. */
  size_t* ids;        /**< Explicit or assigned fold label of each row. */
} Nuisances;

/** @brief Frees native nuisance arrays.
 *  @param fitted Owned nuisance arrays. */
static void clear_nuisances(Nuisances fitted) {
  datamunge_free(fitted.propensity);
  datamunge_free(fitted.control);
  datamunge_free(fitted.ids);
}

/** @brief Validates aligned estimator inputs and counts the treatment arms.
 *  @param outcome Observed outcomes.
 *  @param treatment Treatment assignment.
 *  @param x Covariate matrix.
 *  @param count Zero-initialized counts in control, treatment order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status validate_inputs(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
                                        datamunge_cmat_f64 x, size_t count[2]) {
  if (outcome.size != treatment.size || x.rows != treatment.size ||
      (treatment.size && (!outcome.data || !treatment.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: outcome, treatment and covariates must have one entry per unit");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(x));
  for (size_t i = 0; i < treatment.size; ++i) {
    const int a = datamunge_cvec_i32_get(treatment, i);
    if ((a != 0 && a != 1) || !isfinite(datamunge_cvec_f64_get(outcome, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: treatment must be 0 or 1 and outcomes finite");
    ++count[a];
  }
  if (!count[0] || !count[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: both treatment groups need units");
  return DATAMUNGE_OK;
}

/** @brief Orders fold labels by numeric value, for sparse supplied folds.
 *  @param left First size_t.
 *  @param right Second size_t.
 *  @return Negative, zero, or positive according to the ordering. */
static int order_labels(const void* left, const void* right) {
  const size_t a = *(const size_t*)left, b = *(const size_t*)right;
  return (a > b) - (a < b);
}

/** @brief Replays the stratified Fisher-Yates fold assignment.
 *  @param a Binary treatment indicators.
 *  @param folds Positive number of folds.
 *  @param seed SplitMix64 seed.
 *  @param ids Receives the fold for each row.
 *  @param rows Scratch space of length equal to the sample size.
 *  @return DATAMUNGE_OK or the random source status. */
static datamunge_status stratify(datamunge_cvec_i32 a, size_t folds, uint64_t seed, size_t* ids, size_t* rows) {
  datamunge_random_SplitMix64 generator;
  datamunge_random_SplitMix64_seed(&generator, seed);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&generator);
  size_t offset = 0;
  for (int arm = 0; arm < 2; ++arm) {
    size_t count = 0;
    for (size_t i = 0; i < a.size; ++i)
      if (datamunge_cvec_i32_get(a, i) == arm) rows[count++] = i;
    for (size_t k = count; k > 1; --k) {
      double u;
      DATAMUNGE_TRY(datamunge_random_uniform01(&source, &u));
      const size_t j = (size_t)(u * (double)k) % k, saved = rows[k - 1];
      rows[k - 1] = rows[j];
      rows[j] = saved;
    }
    for (size_t r = 0; r < count; ++r) ids[rows[r]] = (offset + r) % folds;
    offset += count;
  }
  return DATAMUNGE_OK;
}

/** @brief Cross-fitting workspace reused across folds and outcome arms. */
typedef struct FoldWork {
  double* train_x;    /**< Prepared covariates for the current learner. */
  double* test_x;     /**< Current held-out covariates. */
  double* target;     /**< Current training outcomes. */
  double* prediction; /**< Scratch for held-out predictions. */
  int32_t* treatment; /**< Training treatment values for the propensity learner. */
  size_t* test_rows;  /**< Input indices of the held-out rows. */
} FoldWork;

/** @brief Copies a row into a contiguous learner design.
 *  @param x Borrowed input design.
 *  @param row Input row index.
 *  @param dest Destination row. */
static void copy_row(datamunge_cmat_f64 x, size_t row, double* dest) {
  for (size_t j = 0; j < x.cols; ++j) dest[j] = datamunge_cmat_f64_get(x, row, j);
}

/** @brief Checks predictions before scattering back into original row order.
 *  @param pred Contiguous predictions from the current learner.
 *  @param rows Index of each corresponding held-out row.
 *  @param n Number of predictions.
 *  @param out Fitted values in original row order.
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR. */
static datamunge_status save_predictions(const double* pred, const size_t* rows, size_t n, double* out) {
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(pred[i])) return bad_prediction();
    out[rows[i]] = pred[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Fits and predicts all three learners for one held-out fold.
 *  @param outcome Observed outcomes.
 *  @param treatment Binary treatment assignments.
 *  @param x Full design.
 *  @param options Learner callbacks and their contexts.
 *  @param label Fold being predicted.
 *  @param single True only for a single full-sample fit.
 *  @param work Workspace for training and test data.
 *  @param fitted Receives the held-out predictions.
 *  @return DATAMUNGE_OK or a learner, validation, or allocation status. */
static datamunge_status fit_fold(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment, datamunge_cmat_f64 x,
    datamunge_causal_NuisanceOptions options, size_t label, int single, FoldWork work, Nuisances fitted) {
  const size_t n = x.rows, p = x.cols;
  size_t test = 0, train = 0, count[2] = {0};
  for (size_t i = 0; i < n; ++i) {
    const int held = fitted.ids[i] == label;
    if (held) {
      copy_row(x, i, work.test_x + test * p);
      work.test_rows[test++] = i;
    }
    if (!held || single) {
      const int32_t a = datamunge_cvec_i32_get(treatment, i);
      copy_row(x, i, work.train_x + train * p);
      work.treatment[train++] = a;
      ++count[a];
    }
  }
  if (!test) return DATAMUNGE_OK;
  if (!count[0] || !count[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: a training split lacks one treatment group");

  const datamunge_cmat_f64 testing = datamunge_cmat_f64_of(work.test_x, test, p);
  const datamunge_cmat_f64 training = datamunge_cmat_f64_of(work.train_x, train, p);
  const datamunge_vec_f64 pred = datamunge_vec_f64_of(work.prediction, test);
  const datamunge_cvec_i32 arm = datamunge_cvec_i32_of(work.treatment, train);
  if (options.propensity) {
    for (size_t i = 0; i < test; ++i) work.prediction[i] = NAN;
    DATAMUNGE_TRY(options.propensity(training, arm, testing, pred, options.propensity_context));
  } else {
    DATAMUNGE_TRY(datamunge_causal_logistic_propensity_learner(training, arm, testing, pred));
  }
  DATAMUNGE_TRY(save_predictions(work.prediction, work.test_rows, test, fitted.propensity));

  for (int a = 0; a < 2; ++a) {
    size_t rows = 0;
    for (size_t i = 0; i < n; ++i) {
      if ((!single && fitted.ids[i] == label) || datamunge_cvec_i32_get(treatment, i) != a) continue;
      copy_row(x, i, work.train_x + rows * p);
      work.target[rows++] = datamunge_cvec_f64_get(outcome, i);
    }
    const datamunge_cmat_f64 arm_x = datamunge_cmat_f64_of(work.train_x, rows, p);
    const datamunge_cvec_f64 y = datamunge_cvec_f64_of(work.target, rows);
    if (options.outcome) {
      for (size_t i = 0; i < test; ++i) work.prediction[i] = NAN;
      DATAMUNGE_TRY(options.outcome(arm_x, y, testing, pred, options.outcome_context));
    } else {
      DATAMUNGE_TRY(datamunge_causal_linear_outcome_learner(arm_x, y, testing, pred));
    }
    DATAMUNGE_TRY(save_predictions(work.prediction, work.test_rows, test, a ? fitted.treated : fitted.control));
  }
  return DATAMUNGE_OK;
}

/** @brief Fits nuisance models on the complements of the requested folds.
 *  @param outcome Observed outcomes.
 *  @param treatment Binary treatment arms.
 *  @param x Covariates.
 *  @param options Fold and learner settings.
 *  @param out Receives owned out-of-fold data on success.
 *  @return DATAMUNGE_OK or a validation, size, allocation, or learner status. */
static datamunge_status fit_nuisances(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment, datamunge_cmat_f64 x,
    datamunge_causal_NuisanceOptions options, Nuisances* out) {
  size_t counts[2] = {0};
  DATAMUNGE_TRY(validate_inputs(outcome, treatment, x, counts));
  const size_t n = x.rows, p = x.cols;
  const int explicit_folds = options.fold_ids.size != 0;
  if (explicit_folds && (options.fold_ids.size != n || !options.fold_ids.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: fold_ids needs one entry per unit");
  if (!explicit_folds && (!options.folds || options.folds > counts[0] || options.folds > counts[1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: folds must be between 1 and the smaller group size");
  if (p > PTRDIFF_MAX || (p && n > SIZE_MAX / p))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "causal estimator: design too large");

  Nuisances fitted = {datamunge_calloc(n, sizeof(double)), datamunge_calloc(n, 2 * sizeof(double)),
                      NULL, datamunge_calloc(n, sizeof(size_t))};
  void* matrix = datamunge_calloc(n * p, 2 * sizeof(double));
  void* values = datamunge_calloc(n, 2 * sizeof(double));
  int32_t* arms = datamunge_calloc(n, sizeof(int32_t));
  size_t* rows = datamunge_calloc(n, 2 * sizeof(size_t));
  datamunge_status status = DATAMUNGE_OK;
  if (!fitted.propensity || !fitted.control || !fitted.ids || !matrix || !values || !arms || !rows) {
    status = no_memory();
    goto done;
  }
  fitted.treated = fitted.control + n;
  size_t count = options.folds;
  size_t* labels = rows + n;
  if (explicit_folds) {
    for (size_t i = 0; i < n; ++i) labels[i] = fitted.ids[i] = datamunge_cvec_sz_get(options.fold_ids, i);
    qsort(labels, n, sizeof(size_t), order_labels);
    count = 0;
    for (size_t i = 0; i < n; ++i)
      if (!count || labels[i] != labels[count - 1]) labels[count++] = labels[i];
  } else {
    for (size_t i = 0; i < count; ++i) labels[i] = i;
    if (count > 1) {
      status = stratify(treatment, count, options.seed, fitted.ids, rows);
      if (status != DATAMUNGE_OK) goto done;
    }
  }
  const FoldWork work = {matrix, (double*)matrix + n * p, values, (double*)values + n, arms, rows};
  const int single = count == 1 && labels[0] == 0;
  for (size_t k = 0; k < count; ++k) {
    status = fit_fold(outcome, treatment, x, options, labels[k], single, work, fitted);
    if (status != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(rows);
  datamunge_free(arms);
  datamunge_free(values);
  datamunge_free(matrix);
  if (status == DATAMUNGE_OK) *out = fitted;
  else clear_nuisances(fitted);
  return status;
}

/** @brief Provides the default cross-fitting controls.
 *  @return Five stratified folds with seed one and native learners. */
static datamunge_causal_NuisanceOptions default_nuisance(void) {
  return (datamunge_causal_NuisanceOptions){.folds = 5, .seed = 1};
}

datamunge_causal_AipwOptions datamunge_causal_AipwOptions_default(void) {
  return (datamunge_causal_AipwOptions){.nuisance = default_nuisance(), .propensity_bound = .01, .confidence = .95};
}

datamunge_causal_TmleOptions datamunge_causal_TmleOptions_default(void) {
  return (datamunge_causal_TmleOptions){.nuisance = default_nuisance(), .propensity_bound = .025,
                                       .outcome_bound = .0005, .confidence = .95};
}

void datamunge_causal_AipwResult_clear(datamunge_causal_AipwResult* result) {
  if (!result) return;
  datamunge_free(result->influence);
  datamunge_free(result->propensity);
  datamunge_free(result->control_prediction);
  datamunge_free(result->fold_ids);
  *result = (datamunge_causal_AipwResult){0};
}

void datamunge_causal_TmleResult_clear(datamunge_causal_TmleResult* result) {
  if (!result) return;
  datamunge_free(result->influence);
  datamunge_free(result->propensity);
  datamunge_free(result->fold_ids);
  *result = (datamunge_causal_TmleResult){0};
}

/** @brief Clips one value, preserving NaNs for later validation.
 *  @param x Value to clip.
 *  @param lower Lower bound.
 *  @param upper Upper bound.
 *  @return The clipped value. */
static double clip(double x, double lower, double upper) {
  return x < lower ? lower : upper < x ? upper : x;
}

/** @brief Applies the propensity bound and counts changed values.
 *  @param propensity Finite out-of-fold probabilities.
 *  @param n Number of observations.
 *  @param bound Bound in [0, .5).
 *  @param clipped Receives the changed-value count, initially zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid bound, or DATAMUNGE_RUNTIME_ERROR at the boundary. */
static datamunge_status clip_propensity(double* propensity, size_t n, double bound, size_t* clipped) {
  if (!(bound >= 0 && bound < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal estimator: propensity_bound must lie in [0, 0.5)");
  const double upper = 1 - bound;
  for (size_t i = 0; i < n; ++i) {
    const double p = clip(propensity[i], bound, upper);
    *clipped += p != propensity[i];
    propensity[i] = p;
    if (!(p > 0 && p < 1))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
          "causal estimator: propensities of exactly 0 or 1; set a positive propensity_bound");
  }
  return DATAMUNGE_OK;
}

/** @brief Computes normal inference from the centered influence sum of squares.
 *  @param ate Effect estimate.
 *  @param ss Centered sum of squares.
 *  @param n Number of observations.
 *  @param confidence Confidence level.
 *  @param se Receives the standard error.
 *  @param lower Receives the lower limit.
 *  @param upper Receives the upper limit.
 *  @param p Receives the two-sided p-value.
 *  @return DATAMUNGE_OK or a distribution error. */
static datamunge_status influence_inference(double ate, double ss, size_t n, double confidence,
    double* se, double* lower, double* upper, double* p) {
  const double nn = (double)n;
  *se = sqrt(ss / (nn - 1) / nn);
  double z, cdf;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0, 1, &z));
  *lower = ate - z * *se;
  *upper = ate + z * *se;
  DATAMUNGE_TRY(datamunge_random_normal_cdf(fabs(ate) / *se, 0, 1, &cdf));
  *p = 2 * (1 - cdf);
  return DATAMUNGE_OK;
}

/** @brief Computes the AIPW arm means and centered influence.
 *  @param outcome Observed outcomes.
 *  @param treatment Binary arm labels.
 *  @param fit Out-of-fold predictions, with clipped propensities.
 *  @param out Receives the effect means and influence values.
 *  @return Sum of squared centered influence values. */
static double augmented_effect(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment, Nuisances fit,
                               datamunge_causal_AipwResult* out) {
  double control = 0, treated = 0;
  for (size_t i = 0; i < outcome.size; ++i) {
    const double a = datamunge_cvec_i32_get(treatment, i), y = datamunge_cvec_f64_get(outcome, i);
    const double c = fit.control[i] + (1 - a) * (y - fit.control[i]) / (1 - fit.propensity[i]);
    const double t = fit.treated[i] + a * (y - fit.treated[i]) / fit.propensity[i];
    control += c;
    treated += t;
    out->influence[i] = t - c;
  }
  out->control_mean = control / (double)outcome.size;
  out->treated_mean = treated / (double)outcome.size;
  out->ate = out->treated_mean - out->control_mean;
  double ss = 0;
  for (size_t i = 0; i < outcome.size; ++i) {
    out->influence[i] -= out->ate;
    ss += out->influence[i] * out->influence[i];
  }
  return ss;
}

datamunge_status datamunge_causal_cross_fitted_aipw(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_cmat_f64 covariates, const datamunge_causal_AipwOptions* options, datamunge_causal_AipwResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_fitted_aipw: missing result");
  const datamunge_causal_AipwOptions opt = options ? *options : datamunge_causal_AipwOptions_default();
  if (!(opt.confidence > 0 && opt.confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_fitted_aipw: confidence must lie in (0, 1)");
  Nuisances fitted;
  DATAMUNGE_TRY(fit_nuisances(outcome, treatment, covariates, opt.nuisance, &fitted));
  const size_t n = outcome.size;
  datamunge_causal_AipwResult result = {.size = n, .propensity = fitted.propensity, .control_prediction = fitted.control,
                                        .treated_prediction = fitted.treated, .fold_ids = fitted.ids};
  datamunge_status status = clip_propensity(fitted.propensity, n, opt.propensity_bound, &result.clipped);
  if (status == DATAMUNGE_OK) {
    result.influence = datamunge_calloc(n, sizeof(double));
    if (!result.influence) {
      status = no_memory();
    } else {
      const double ss = augmented_effect(outcome, treatment, fitted, &result);
      status = influence_inference(result.ate, ss, n, opt.confidence, &result.standard_error,
                                   &result.lower, &result.upper, &result.p_value);
    }
  }
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_causal_AipwResult_clear(&result);
  return status;
}

/** @brief Inverse logit for the TMLE fluctuation.
 *  @param eta Linear predictor.
 *  @return Probability. */
static double expit(double eta) {
  return 1 / (1 + exp(-eta));
}

/** @brief Logistic targeting data with both arm-specific offsets and clever covariates. */
typedef struct Fluctuation {
  datamunge_cvec_i32 treatment; /**< Treatment for every row. */
  const double* y;              /**< Scaled observations. */
  double* q[2];                 /**< Initial offsets; overwritten with updated probabilities after fitting. */
  double* h[2];                 /**< Clever covariates. */
} Fluctuation;

/** @brief Evaluates a treatment arm's logistic fluctuation score.
 *  @param d Prepared fluctuation data.
 *  @param arm Control or treated arm.
 *  @param eps Fluctuation coefficient.
 *  @param information Receives the scalar Fisher information.
 *  @return Score in the selected arm. */
static double fluctuation_score(const Fluctuation* d, int arm, double eps, double* information) {
  double score = 0;
  *information = 0;
  for (size_t i = 0; i < d->treatment.size; ++i) {
    if (datamunge_cvec_i32_get(d->treatment, i) != arm) continue;
    const double h = d->h[arm][i], p = expit(d->q[arm][i] + eps * h);
    score += h * (d->y[i] - p);
    *information += h * h * p * (1 - p);
  }
  return score;
}

/** @brief Fits the two scalar fluctuation equations with step halving.
 *  @param d Prepared fluctuation data.
 *  @param out Receives coefficients, iteration count and convergence. */
static void fit_fluctuation(const Fluctuation* d, datamunge_causal_TmleResult* out) {
  const double n = (double)d->treatment.size;
  out->converged = 1;
  for (int arm = 0; arm < 2; ++arm) {
    double eps = 0;
    int solved = 0;
    for (size_t it = 0; it < 100; ++it) {
      double information;
      const double score = fluctuation_score(d, arm, eps, &information);
      const double current = fabs(score);
      if (current < 1e-12 * n) {
        solved = 1;
        break;
      }
      double step = score / information;
      for (int k = 0; k < 60; ++k) {
        double unused;
        if (fabs(fluctuation_score(d, arm, eps + step, &unused)) < current) break;
        step /= 2;
      }
      eps += step;
      ++out->iterations;
    }
    out->converged = out->converged && solved;
    out->epsilon[arm] = eps;
  }
}

/** @brief Selects the scale for a bounded continuous or binary response.
 *  @param outcome Original outcomes.
 *  @param options Explicit range or sample extrema.
 *  @param lo Receives the chosen minimum.
 *  @param hi Receives the chosen maximum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status outcome_scale(datamunge_cvec_f64 outcome, datamunge_causal_TmleOptions options,
                                       double* lo, double* hi) {
  if (options.has_outcome_range) {
    *lo = options.outcome_min;
    *hi = options.outcome_max;
    if (!(*hi > *lo))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: outcome_range must contain every outcome");
    for (size_t i = 0; i < outcome.size; ++i) {
      const double y = datamunge_cvec_f64_get(outcome, i);
      if (y < *lo || y > *hi)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: outcome_range must contain every outcome");
    }
  } else {
    *lo = *hi = datamunge_cvec_f64_get(outcome, 0);
    for (size_t i = 1; i < outcome.size; ++i) {
      const double y = datamunge_cvec_f64_get(outcome, i);
      if (y < *lo) *lo = y;
      if (y > *hi) *hi = y;
    }
    if (!(*hi > *lo))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: outcomes must not all be equal");
  }
  return DATAMUNGE_OK;
}

/** @brief Updates the outcome predictions, effect estimate, and centered efficient influence values.
 *  @param d Fluctuation data, whose offsets receive the updated probabilities.
 *  @param lo Lower outcome bound.
 *  @param width Outcome scale width.
 *  @param fit Receives the outcome means, ATE and influence.
 *  @return Sum of squared influence values. */
static double targeted_effect(Fluctuation d, double lo, double width, datamunge_causal_TmleResult* fit) {
  const size_t n = d.treatment.size;
  double m0 = 0, m1 = 0;
  for (size_t i = 0; i < n; ++i) {
    d.q[1][i] = expit(d.q[1][i] + fit->epsilon[1] * d.h[1][i]);
    d.q[0][i] = expit(d.q[0][i] + fit->epsilon[0] * d.h[0][i]);
    m1 += d.q[1][i] / (double)n;
    m0 += d.q[0][i] / (double)n;
  }
  const double psi = m1 - m0;
  fit->ate = psi * width;
  fit->treated_mean = lo + m1 * width;
  fit->control_mean = lo + m0 * width;
  double ss = 0;
  for (size_t i = 0; i < n; ++i) {
    const double q0 = d.q[0][i], q1 = d.q[1][i];
    const double residual = datamunge_cvec_i32_get(d.treatment, i) ?
        d.h[1][i] * (d.y[i] - q1) : -d.h[0][i] * (d.y[i] - q0);
    fit->influence[i] = (residual + q1 - q0 - psi) * width;
    ss += fit->influence[i] * fit->influence[i];
  }
  return ss;
}

/** @brief Runs the bounded-outcome targeting step on clipped nuisance predictions.
 *  @param outcome Original outcomes.
 *  @param treatment Binary treatment.
 *  @param opt Outcome bound, range and confidence.
 *  @param fitted Owned fitted arrays, with outcome predictions reused for scratch.
 *  @param out Receives the targeted estimates and influence values.
 *  @return DATAMUNGE_OK or validation, allocation or inference status. */
static datamunge_status target(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_causal_TmleOptions opt, Nuisances fitted, datamunge_causal_TmleResult* out) {
  double lo, hi;
  DATAMUNGE_TRY(outcome_scale(outcome, opt, &lo, &hi));
  const size_t n = outcome.size;
  double* work = datamunge_calloc(n, 3 * sizeof(double));
  out->influence = datamunge_calloc(n, sizeof(double));
  if (!work || !out->influence) {
    datamunge_free(work);
    return no_memory();
  }
  const double width = hi - lo, b = opt.outcome_bound;
  const Fluctuation data = {treatment, work, {fitted.control, fitted.treated}, {work + n, work + 2 * n}};
  double initial = 0;
  for (size_t i = 0; i < n; ++i) {
    work[i] = (datamunge_cvec_f64_get(outcome, i) - lo) / width;
    const double p0 = clip((fitted.control[i] - lo) / width, b, 1 - b);
    const double p1 = clip((fitted.treated[i] - lo) / width, b, 1 - b);
    fitted.control[i] = log(p0 / (1 - p0));
    fitted.treated[i] = log(p1 / (1 - p1));
    data.h[0][i] = 1 / (1 - fitted.propensity[i]);
    data.h[1][i] = 1 / fitted.propensity[i];
    initial += (expit(fitted.treated[i]) - expit(fitted.control[i])) / (double)n;
  }
  out->initial_ate = initial * width;
  fit_fluctuation(&data, out);
  const double ss = targeted_effect(data, lo, width, out);
  datamunge_free(work);
  return influence_inference(out->ate, ss, n, opt.confidence, &out->standard_error,
                             &out->lower, &out->upper, &out->p_value);
}

datamunge_status datamunge_causal_targeted_mle(datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
    const datamunge_causal_TmleOptions* options, datamunge_causal_TmleResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: missing result");
  const datamunge_causal_TmleOptions opt = options ? *options : datamunge_causal_TmleOptions_default();
  if (!(opt.confidence > 0 && opt.confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: confidence must lie in (0, 1)");
  if (!(opt.outcome_bound > 0 && opt.outcome_bound < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "targeted_mle: outcome_bound must lie in (0, 0.5)");
  Nuisances fitted;
  DATAMUNGE_TRY(fit_nuisances(outcome, treatment, covariates, opt.nuisance, &fitted));
  datamunge_causal_TmleResult result = {.size = outcome.size, .propensity = fitted.propensity, .fold_ids = fitted.ids};
  datamunge_status status = clip_propensity(result.propensity, outcome.size, opt.propensity_bound, &result.clipped);
  if (status == DATAMUNGE_OK) status = target(outcome, treatment, opt, fitted, &result);
  datamunge_free(fitted.control);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_causal_TmleResult_clear(&result);
  return status;
}
