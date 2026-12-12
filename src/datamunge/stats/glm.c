/** @file glm.c
 *  @brief Prepared-design GLM fitting and inference by QR and damped IRLS.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/glm.h>

#include <float.h>
#include <math.h>
#include <string.h>

#include "normality_plots_impl.h"

/** @brief Double-precision circle constant used by the Gaussian likelihood. */
static const double glm_pi = 3.14159265358979323846;

/** @brief log(2 pi) base uses the long-double circle constant for grouped likelihood. */
static const long double grouped_pi = 3.141592653589793238462643383279502884L;

/** @brief Bundles borrowed design inputs and scratch space used during fitting. */
typedef struct GlmWorkspace {
  datamunge_cmat_f64 design;       /**< Prepared design. */
  datamunge_cvec_f64 raw;          /**< Raw response or successes. */
  datamunge_cvec_f64 weights;      /**< Optional multiplicative weights on rows. */
  datamunge_cvec_f64 trials;       /**< Optional binomial trial counts. */
  datamunge_stats_GLMOptions opt;  /**< Fit options. */
  double* y;                      /**< Ungrouped values or success proportions. */
  double* prior;                  /**< Effective prior weights, including trials. */
  double* zw;                     /**< Weighted working response. */
  double* candidate_eta;          /**< Link-scale trial update. */
  double* candidate_mu;           /**< Response-scale trial update. */
  double* proposed;               /**< Coefficients of the full-step proposal. */
  double* previous;               /**< Coefficients before the current update. */
  datamunge_mat_f64 weighted;      /**< Weighted design. */
  datamunge_mat_f64 q;             /**< Orthogonal QR factor. */
  datamunge_mat_f64 r;             /**< Upper triangular QR factor. */
  datamunge_mat_f64 ri;            /**< Inverse of the leading square R block. */
} GlmWorkspace;

datamunge_stats_GLMOptions datamunge_stats_GLMOptions_default(void) {
  return (datamunge_stats_GLMOptions){.family=DATAMUNGE_STATS_GLM_GAUSSIAN, .link=DATAMUNGE_STATS_GLM_LOGIT,
                                      .max_iter=25, .tolerance=1e-8, .has_intercept=1};
}

void datamunge_stats_GLMResult_clear(datamunge_stats_GLMResult* result) {
  if (!result) return;
  datamunge_free(result->coefficients);
  datamunge_free(result->fitted);
  datamunge_free(result->information_inverse);
  *result = (datamunge_stats_GLMResult){0};
}

/** @brief Reads a row's multiplicative weight, defaulting to one.
 *  @param w Fit workspace.
 *  @param row Design row.
 *  @return Multiplicative weight. */
static double row_weight(const GlmWorkspace* w, size_t row) {
  return w->weights.size ? datamunge_cvec_f64_get(w->weights, row) : 1;
}

/** @brief Validates an observation on the raw response scale.
 *  @param family Response family.
 *  @param grouped Nonzero for success counts.
 *  @param y Raw outcome.
 *  @param trials Number of trials in a group.
 *  @return DATAMUNGE_OK or a response error. */
static datamunge_status validate_response(datamunge_stats_GLMFamily family, int grouped, double y, double trials) {
  if (!grouped)
    return datamunge_stats_glm_validate_response(family, y);
  if (!isfinite(trials) || trials <= 0 || trials != floor(trials) ||
      !isfinite(y) || y < 0 || y > trials || y != floor(y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "GLM: grouped counts must be integers with 0 <= successes <= trials");
  return DATAMUNGE_OK;
}

/** @brief Computes the effective weight after checking both weight scales.
 *  @param weight Original row weight.
 *  @param trials Number of trials, or one.
 *  @param out Receives the effective weight.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status effective_weight(double weight, double trials, double* out) {
  if (!(weight > 0) || !isfinite(weight))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: fitted row weights must be finite and strictly positive");
  const double prior = weight * trials;
  if (!(prior > 0) || !isfinite(prior))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: effective trial weight must be finite and positive");
  *out = prior;
  return DATAMUNGE_OK;
}

/** @brief Validates and prepares retained responses, including grouped-binomial weights.
 *  @param w Workspace receiving responses and effective weights.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status prepare_responses(GlmWorkspace* w) {
  for (size_t i = 0; i < w->design.rows; ++i) {
    const double y = datamunge_cvec_f64_get(w->raw, i);
    const double trials = w->trials.size ? datamunge_cvec_f64_get(w->trials, i) : 1;
    DATAMUNGE_TRY(validate_response(w->opt.family, w->trials.size != 0, y, trials));
    DATAMUNGE_TRY(effective_weight(row_weight(w, i), trials, &w->prior[i]));
    w->y[i] = y / trials;
  }
  return DATAMUNGE_OK;
}

/** @brief Copies one design row to the weighted matrix.
 *  @param w Fit workspace.
 *  @param row Row index.
 *  @param scale Square root of the working weight. */
static void weight_row(GlmWorkspace* w, size_t row, double scale) {
  for (size_t j = 0; j < w->design.cols; ++j)
    *datamunge_mat_f64_at(w->weighted, row, j) = datamunge_cmat_f64_get(w->design, row, j) * scale;
}

/** @brief Builds the weighted system for the current IRLS step.
 *  @param w Fit workspace.
 *  @param fit Current fit.
 *  @return QR factorization or least-squares status. */
static datamunge_status propose_update(GlmWorkspace* w, const datamunge_stats_GLMResult* fit) {
  for (size_t i = 0; i < w->design.rows; ++i) {
    const double eta = fit->linear_predictor[i], mu = fit->fitted[i];
    const double gp = datamunge_stats_glm_working_derivative(w->opt.family, eta, mu, w->opt.link);
    const double z = eta + (w->y[i] - mu) * gp;
    const double v = datamunge_stats_glm_variance(w->opt.family, mu);
    const double sw = sqrt(w->prior[i] / (gp * gp * v));
    weight_row(w, i, sw);
    w->zw[i] = z * sw;
  }
  DATAMUNGE_TRY(datamunge_linalg_qr_f64(datamunge_mat_f64_const(w->weighted), w->q, w->r));
  return datamunge_linalg_QRDecomposition_solve_f64(datamunge_mat_f64_const(w->q), datamunge_mat_f64_const(w->r),
      datamunge_cvec_f64_of(w->zw, w->design.rows), datamunge_vec_f64_of(w->proposed, w->design.cols));
}

/** @brief Evaluates a candidate coefficient update on the entire design.
 *  @param w Fit workspace.
 *  @param fit Fit whose coefficients receive the trial step.
 *  @param step Fraction of the proposal to apply.
 *  @param deviance Receives total deviance.
 *  @return Nonzero when all trial values and the deviance stay in the finite family domain. */
static int evaluate_update(GlmWorkspace* w, datamunge_stats_GLMResult* fit, double step, double* deviance) {
  const size_t p = w->design.cols;
  const datamunge_stats_GLMFamily family = w->opt.family;
  for (size_t j = 0; j < p; ++j)
    fit->coefficients[j] = step == 1.0 ? w->proposed[j] : w->previous[j] + step * (w->proposed[j] - w->previous[j]);
  int valid = 1;
  *deviance = 0;
  for (size_t i = 0; i < w->design.rows; ++i) {
    double eta = 0;
    for (size_t j = 0; j < p; ++j)
      eta += datamunge_cmat_f64_get(w->design, i, j) * fit->coefficients[j];
    const double mu = datamunge_stats_glm_inverse_link(family, eta, w->opt.link);
    w->candidate_eta[i] = eta;
    w->candidate_mu[i] = mu;
    valid = valid && isfinite(eta) && isfinite(mu) && (family == DATAMUNGE_STATS_GLM_GAUSSIAN || mu > 0) &&
            (family != DATAMUNGE_STATS_GLM_GAMMA || eta > 0);
    *deviance += w->prior[i] * datamunge_stats_glm_unit_deviance(family, w->y[i], mu);
  }
  return valid && isfinite(*deviance);
}

/** @brief Fits coefficients with deviance-guarded IRLS and emits the original update trace.
 *  @param w Fit workspace.
 *  @param fit Receives accepted coefficients, predictions and iteration diagnostics.
 *  @return DATAMUNGE_OK, an underlying fit or callback status, or DATAMUNGE_RUNTIME_ERROR. */
static datamunge_status irls(GlmWorkspace* w, datamunge_stats_GLMResult* fit) {
  const size_t n = w->design.rows, p = w->design.cols;
  for (size_t i = 0; i < n; ++i) {
    const double mu = datamunge_stats_glm_initial_mean(w->opt.family, w->y[i], w->prior[i]);
    fit->fitted[i] = mu;
    DATAMUNGE_TRY(datamunge_stats_glm_link(w->opt.family, mu, w->opt.link, &fit->linear_predictor[i]));
  }
  for (size_t i = 0; i < n; ++i)
    fit->deviance += w->prior[i] * datamunge_stats_glm_unit_deviance(w->opt.family, w->y[i], fit->fitted[i]);

  for (size_t iter = 0; iter < w->opt.max_iter; ++iter) {
    DATAMUNGE_TRY(propose_update(w, fit));
    memcpy(w->previous, fit->coefficients, p * sizeof(double));
    double step = 1, deviance;
    for (;;) {
      const int valid = evaluate_update(w, fit, step, &deviance);
      if (valid && (iter == 0 || deviance <= fit->deviance + 1e-12 * (1.0 + fabs(fit->deviance)))) break;
      if (iter == 0 || step < 1e-12)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLM: IRLS step left the finite family domain; no valid update");
      step *= 0.5;
    }
    memcpy(fit->fitted, w->candidate_mu, n * sizeof(double));
    memcpy(fit->linear_predictor, w->candidate_eta, n * sizeof(double));
    const double change = fabs(deviance - fit->deviance) / (0.1 + fabs(deviance));
    if (w->opt.iteration)
      DATAMUNGE_TRY(w->opt.iteration(datamunge_cvec_f64_of(fit->coefficients, p), deviance, change, step,
                                    w->opt.userdata));
    fit->iterations = iter + 1;
    fit->deviance = deviance;
    if (change < w->opt.tolerance) {
      fit->converged = 1;
      break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Selects known unit dispersion versus estimated Pearson dispersion.
 *  @param family Response family.
 *  @return Nonzero for binomial and Poisson. */
static int fixed_dispersion(datamunge_stats_GLMFamily family) {
  return family == DATAMUNGE_STATS_GLM_BINOMIAL || family == DATAMUNGE_STATS_GLM_POISSON;
}

/** @brief Computes the Stirling approximation error for a positive count.
 *  @param count Positive binomial count.
 *  @return Difference between log factorial and the leading Stirling approximation. */
static long double stirling_error(long double count) {
  if (count < 16) {
    const long double next = count + 1;
    const long double gamma = lgammal(next);
    const long double log_count = logl(count);
    const long double log_tau = logl(2 * grouped_pi);
    return gamma - ((count + .5L) * log_count - count + .5L * log_tau);
  }
  const long double inv = 1 / count, x = inv * inv;
  return inv * (1 / 12.0L + x * (-1 / 360.0L + x * (1 / 1260.0L +
                x * (-1 / 1680.0L + x * (1 / 1188.0L - x * 691 / 360360.0L)))));
}

/** @brief Evaluates grouped-binomial log mass using Loader's saturated mass and deviance.
 *  @param trials Positive integer count of trials.
 *  @param successes Positive count no larger than trials, or zero.
 *  @param probability Fitted probability.
 *  @return Binomial log probability.
 *  @par References
 *  - C. Loader (2002). Fast and Accurate Computation of Binomial Probabilities.
 *    https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf */
static long double grouped_log_mass(long double trials, long double successes, long double probability) {
  const long double failures = trials - successes;
  // Materialize long-double arguments and results before combining calls on TinyCC's x87 path.
  if (successes == 0) {
    const long double negative_probability = -probability;
    const long double log_probability = log1pl(negative_probability);
    return trials * log_probability;
  }
  if (failures == 0) {
    const long double log_probability = logl(probability);
    return trials * log_probability;
  }
  const long double trial_error = stirling_error(trials);
  const long double success_error = stirling_error(successes);
  const long double failure_error = stirling_error(failures);
  const long double log_tau = logl(2 * grouped_pi);
  const long double log_successes = logl(successes);
  const long double log_failures = logl(failures);
  const long double log_trials = logl(trials);
  const long double saturated = trial_error - success_error - failure_error
      - .5L * (log_tau + log_successes + log_failures - log_trials);
  const long double success_mean = trials * probability, failure_mean = trials * (1 - probability);
  const long double success_part = datamunge_stats_binomial_deviance_part(successes, success_mean);
  const long double failure_part = datamunge_stats_binomial_deviance_part(failures, failure_mean);
  return saturated - success_part - failure_part;
}

/** @brief Computes family likelihood contribution before charging for the fitted coefficients.
 *  @param w Fit workspace.
 *  @param fit Estimated model.
 *  @return Minus twice the likelihood with any dispersion penalty, or NaN for fractional Poisson. */
static double family_aic(const GlmWorkspace* w, const datamunge_stats_GLMResult* fit) {
  const size_t n = w->design.rows;
  const double* mu = fit->fitted;
  double ll = 0;
  switch (w->opt.family) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN: {
      double log_weights = 0.0;
      for (size_t i = 0; i < n; ++i) log_weights += log(w->prior[i]);
      return (double)n * (log(fit->deviance / (double)n * 2.0 * glm_pi) + 1.0) + 2.0 - log_weights;
    }
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      for (size_t i = 0; i < n; ++i)
        ll += w->prior[i] * (w->y[i] * log(mu[i]) + (1.0 - w->y[i]) * log(1.0 - mu[i]));
      return -2.0 * ll;
    case DATAMUNGE_STATS_GLM_POISSON:
      for (size_t i = 0; i < n; ++i) {
        if (w->y[i] != floor(w->y[i])) return NAN;
        ll += w->prior[i] * (w->y[i] * log(mu[i]) - mu[i] - lgamma(w->y[i] + 1.0));
      }
      return -2.0 * ll;
    case DATAMUNGE_STATS_GLM_GAMMA: {
      double total = 0;
      for (size_t i = 0; i < n; ++i) total += w->prior[i];
      const double disp = fit->deviance / total, shape = 1.0 / disp;
      for (size_t i = 0; i < n; ++i) {
        const double scale = mu[i] * disp, y = w->y[i];
        const double logpdf = (shape - 1.0) * log(y) - y / scale - shape * log(scale) - lgamma(shape);
        ll += w->prior[i] * logpdf;
      }
      return -2.0 * ll + 2.0;
    }
  }
  return 0;
}

/** @brief Reconstructs the final weighted design for inference and marks binomial boundary fits.
 *  @param w Fit workspace.
 *  @param fit Fitted values, receiving final weights and boundary flag.
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR for invalid weights. */
static datamunge_status final_weights(GlmWorkspace* w, datamunge_stats_GLMResult* fit) {
  for (size_t i = 0; i < w->design.rows; ++i) {
    const double mu = fit->fitted[i], gp = datamunge_stats_glm_working_derivative(w->opt.family, fit->linear_predictor[i], mu, w->opt.link);
    const double weight = w->prior[i] / (gp * gp * datamunge_stats_glm_variance(w->opt.family, mu));
    if (!(weight > 0.0) || !isfinite(weight))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLM: nonfinite or zero final working weight");
    fit->final_weights[i] = weight;
    if (w->opt.family == DATAMUNGE_STATS_GLM_BINOMIAL && (mu < 1e-8 || mu > 1.0 - 1e-8))
      fit->boundary = 1;
    weight_row(w, i, sqrt(weight));
  }
  return DATAMUNGE_OK;
}

/** @brief Computes the null deviance and the fitted dispersion.
 *  @param w Fit workspace.
 *  @param fit Receives deviance and dispersion summaries. */
static void dispersion_summaries(const GlmWorkspace* w, datamunge_stats_GLMResult* fit) {
  const size_t n = w->design.rows, p = w->design.cols;
  double wsum = 0, ysum = 0;
  for (size_t i = 0; i < n; ++i) {
    wsum += w->prior[i];
    ysum += w->prior[i] * w->y[i];
  }
  const double y_bar = w->opt.has_intercept ? ysum / wsum :
      datamunge_stats_glm_inverse_link(w->opt.family, 0, w->opt.link);
  for (size_t i = 0; i < n; ++i)
    fit->null_deviance += w->prior[i] * datamunge_stats_glm_unit_deviance(w->opt.family, w->y[i], y_bar);
  fit->dispersion = 1;
  if (!fixed_dispersion(w->opt.family)) {
    double pearson = 0;
    for (size_t i = 0; i < n; ++i) {
      const double v = datamunge_stats_glm_variance(w->opt.family, fit->fitted[i]), d = w->y[i] - fit->fitted[i];
      pearson += w->prior[i] * d * d / v;
    }
    fit->dispersion = pearson / (double)(n - p);
  }
}

/** @brief Builds inverse information, covariance, and coefficient-level inference.
 *  @param w Workspace containing the design weighted at the final fit.
 *  @param fit Receives covariance and inference.
 *  @return DATAMUNGE_OK or a status from QR, matrix multiplication, or the reference distribution. */
static datamunge_status coefficient_summaries(GlmWorkspace* w, datamunge_stats_GLMResult* fit) {
  const size_t p = w->design.cols;
  DATAMUNGE_TRY(datamunge_linalg_qr_f64(datamunge_mat_f64_const(w->weighted), w->q, w->r));
  DATAMUNGE_TRY(datamunge_linalg_QRDecomposition_r_inverse_f64(datamunge_mat_f64_const(w->q),
      datamunge_mat_f64_const(w->r), w->ri));
  const datamunge_cmat_f64 ri = datamunge_mat_f64_const(w->ri);
  const datamunge_cmat_f64 rit = {ri.data, p, p, ri.col_stride, ri.row_stride};
  DATAMUNGE_TRY(datamunge_linalg_dense_matmul_f64(ri, rit, datamunge_mat_f64_of(fit->information_inverse, p, p)));
  for (size_t i = 0; i < p * p; ++i)
    fit->covariance[i] = fit->information_inverse[i] * fit->dispersion;
  for (size_t j = 0; j < p; ++j) {
    const double diagonal = fit->covariance[j * p + j];
    const double se = sqrt(diagonal > 0 ? diagonal : 0);
    const double statistic = fit->coefficients[j] / se;
    const double t = fabs(statistic);
    fit->standard_errors[j] = se;
    fit->test_statistics[j] = statistic;
    double cdf;
    if (fixed_dispersion(w->opt.family)) {
      DATAMUNGE_TRY(datamunge_random_normal_cdf(t, 0.0, 1.0, &cdf));
    } else {
      DATAMUNGE_TRY(datamunge_random_student_t_cdf(t, (double)(w->design.rows - p), &cdf));
    }
    fit->p_values[j] = 2.0 * (1.0 - cdf);
  }
  return DATAMUNGE_OK;
}

/** @brief Computes a row's inverse-information quadratic form.
 *  @param design Matrix of predictor rows.
 *  @param row Predictor row index.
 *  @param information Inverse information matrix.
 *  @return x' information x. */
static double quadratic_form(datamunge_cmat_f64 design, size_t row, datamunge_cmat_f64 information) {
  double q = 0;
  for (size_t a = 0; a < design.cols; ++a) {
    double acc = 0;
    for (size_t b = 0; b < design.cols; ++b)
      acc += datamunge_cmat_f64_get(information, a, b) * datamunge_cmat_f64_get(design, row, b);
    q += datamunge_cmat_f64_get(design, row, a) * acc;
  }
  return q;
}

/** @brief Computes leverage and three residual diagnostics on each retained row.
 *  @param w Fit workspace.
 *  @param fit Receives row diagnostics. */
static void residual_summaries(const GlmWorkspace* w, datamunge_stats_GLMResult* fit) {
  const size_t p = w->design.cols;
  const datamunge_cmat_f64 info = datamunge_cmat_f64_of(fit->information_inverse, p, p);
  for (size_t i = 0; i < w->design.rows; ++i) {
    fit->leverage[i] = fit->final_weights[i] * quadratic_form(w->design, i, info);
    const double mu = fit->fitted[i], y = w->y[i];
    const double d = w->prior[i] * datamunge_stats_glm_unit_deviance(w->opt.family, y, mu);
    fit->deviance_residuals[i] = (y >= mu ? 1.0 : -1.0) * sqrt(d > 0 ? d : 0);
    fit->pearson_residuals[i] = sqrt(w->prior[i]) * (y - mu) / sqrt(datamunge_stats_glm_variance(w->opt.family, mu));
    const double residual_leverage = 1.0 - fit->leverage[i];
    fit->standardized_residuals[i] = fit->deviance_residuals[i] /
        sqrt(fit->dispersion * (residual_leverage > 1e-12 ? residual_leverage : 1e-12));
  }
}

/** @brief Computes the AIC, including exact grouped likelihood when counts are supplied.
 *  @param w Fit workspace.
 *  @param fit Fitted values and deviance.
 *  @return AIC including the coefficient-count penalty. */
static double model_aic(const GlmWorkspace* w, const datamunge_stats_GLMResult* fit) {
  if (!w->trials.size)
    return family_aic(w, fit) + 2.0 * (double)w->design.cols;
  long double ll = 0;
  for (size_t i = 0; i < w->design.rows; ++i) {
    const long double trials = datamunge_cvec_f64_get(w->trials, i);
    const long double successes = datamunge_cvec_f64_get(w->raw, i);
    const long double probability = fit->fitted[i], weight = row_weight(w, i);
    const long double mass = grouped_log_mass(trials, successes, probability);
    ll += weight * mass;
  }
  const long double p = (long double)w->design.cols;
  return (double)(2 * (p - ll));
}

/** @brief Validates fitting controls before preparing the design.
 *  @param options IRLS controls.
 *  @param grouped Whether trial counts were requested.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status check_options(const datamunge_stats_GLMOptions* options, int grouped) {
  if (!(options->tolerance > 0) || !isfinite(options->tolerance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: tol must be positive and finite");
  if ((unsigned)options->family > DATAMUNGE_STATS_GLM_GAMMA)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: unknown family");
  if (!options->max_iter) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: max_iter must be at least 1");
  if ((unsigned)options->link > DATAMUNGE_STATS_GLM_CLOGLOG)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: unknown binomial link");
  if (options->family != DATAMUNGE_STATS_GLM_BINOMIAL && (grouped || options->link != DATAMUNGE_STATS_GLM_LOGIT))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: trial counts and alternate binomial links require the binomial family");
  return DATAMUNGE_OK;
}

/** @brief Validates dimensions and finite values of the expanded design.
 *  @param design Numeric predictor matrix.
 *  @param grouped Nonzero for grouped binomial fitting.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status check_design_values(datamunge_cmat_f64 design, int grouped) {
  const size_t n = design.rows, p = design.cols;
  if (!p || n < p || (!grouped && n == p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: insufficient observations for the number of coefficients");
  if (n > SIZE_MAX / n || n > PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GLM: design too large");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(datamunge_cmat_f64_get(design, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: design values must be finite");
  return DATAMUNGE_OK;
}

/** @brief Checks native fit settings, matching input shapes and finite design values.
 *  @param w Borrowed inputs and controls.
 *  @return DATAMUNGE_OK or the first validation status. */
static datamunge_status check_design(const GlmWorkspace* w) {
  const size_t n = w->design.rows, p = w->design.cols;
  DATAMUNGE_TRY(check_options(&w->opt, w->trials.size != 0));
  if (!p || n < p || (!w->trials.size && n == p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: insufficient observations for the number of coefficients");
  if (!w->design.data || w->raw.size != n || !w->raw.data ||
      (w->weights.size && (w->weights.size != n || !w->weights.data)) ||
      (w->trials.size && (w->trials.size != n || !w->trials.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: design and row arrays must describe the same observations");
  return check_design_values(w->design, w->trials.size != 0);
}

datamunge_status datamunge_stats_glm_fit(datamunge_cmat_f64 design, datamunge_cvec_f64 response,
    datamunge_cvec_f64 weights, datamunge_cvec_f64 trials, const datamunge_stats_GLMOptions* options,
    datamunge_stats_GLMResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: missing fit output");
  GlmWorkspace w = {.design=design, .raw=response, .weights=weights, .trials=trials,
                    .opt=options ? *options : datamunge_stats_GLMOptions_default()};
  DATAMUNGE_TRY(check_design(&w));
  const size_t n = design.rows, p = design.cols;
  datamunge_stats_GLMResult fit = {.observations=n, .coefficients_count=p};
  double* nwork = datamunge_calloc(n, 5 * sizeof(double));
  double* pwork = datamunge_calloc(p, 2 * sizeof(double));
  double* weighted = datamunge_calloc(n * p, sizeof(double));
  double* q = datamunge_calloc(n * n, sizeof(double));
  double* r = datamunge_calloc(n * p, sizeof(double));
  double* ri = datamunge_calloc(p * p, sizeof(double));
  fit.coefficients = datamunge_calloc(p, 4 * sizeof(double));
  fit.fitted = datamunge_calloc(n, 7 * sizeof(double));
  fit.information_inverse = datamunge_calloc(p * p, 2 * sizeof(double));
  datamunge_status status;
  if (!nwork || !pwork || !weighted || !q || !r || !ri ||
      !fit.coefficients || !fit.fitted || !fit.information_inverse) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: allocation failed");
    goto done;
  }
  w.y = nwork;
  w.prior = nwork + n;
  w.zw = nwork + 2 * n;
  w.candidate_eta = nwork + 3 * n;
  w.candidate_mu = nwork + 4 * n;
  w.proposed = pwork;
  w.previous = pwork + p;
  w.weighted = datamunge_mat_f64_of(weighted, n, p);
  w.q = datamunge_mat_f64_of(q, n, n);
  w.r = datamunge_mat_f64_of(r, n, p);
  w.ri = datamunge_mat_f64_of(ri, p, p);
  fit.linear_predictor = fit.fitted + n;
  fit.final_weights = fit.fitted + 2 * n;
  fit.leverage = fit.fitted + 3 * n;
  fit.deviance_residuals = fit.fitted + 4 * n;
  fit.pearson_residuals = fit.fitted + 5 * n;
  fit.standardized_residuals = fit.fitted + 6 * n;
  fit.standard_errors = fit.coefficients + p;
  fit.test_statistics = fit.coefficients + 2 * p;
  fit.p_values = fit.coefficients + 3 * p;
  fit.covariance = fit.information_inverse + p * p;

  status = prepare_responses(&w);
  if (status != DATAMUNGE_OK) goto done;
  status = irls(&w, &fit);
  if (status != DATAMUNGE_OK) goto done;
  status = final_weights(&w, &fit);
  if (status != DATAMUNGE_OK) goto done;
  dispersion_summaries(&w, &fit);
  status = coefficient_summaries(&w, &fit);
  if (status != DATAMUNGE_OK) goto done;
  residual_summaries(&w, &fit);
  fit.aic = model_aic(&w, &fit);
done:
  datamunge_free(ri);
  datamunge_free(r);
  datamunge_free(q);
  datamunge_free(weighted);
  datamunge_free(pwork);
  datamunge_free(nwork);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_GLMResult_clear(&fit);
  return status;
}

void datamunge_stats_GLMFormulaFit_clear(datamunge_stats_GLMFormulaFit* model) {
  if (!model) return;
  datamunge_stats_DesignInfo_free(&model->design);
  datamunge_stats_GLMResult_clear(&model->fit);
  datamunge_free(model->design_matrix);
  datamunge_free(model->response);
  datamunge_free(model->prior_weights);
  datamunge_free(model->fitted_rows);
  *model = (datamunge_stats_GLMFormulaFit){0};
}

/** @brief Looks up a named source column without reading its cells.
 *  @param frame Borrowed frame.
 *  @param name Length-aware column name.
 *  @return A borrowed column or NULL if absent. */
static const datamunge_dstruct_ColumnView* frame_column(const datamunge_stats_FormulaFrame* frame, datamunge_text name) {
  for (size_t j = 0; j < frame->ncols; ++j)
    if (name.size == frame->names[j].size && (!name.size || !memcmp(name.data, frame->names[j].data, name.size)))
      return &frame->columns[j];
  return NULL;
}

/** @brief Reads a numeric cell and reports whether it is valid.
 *  @param column Borrowed source column.
 *  @param name Column name for diagnostics.
 *  @param i Zero-based row index.
 *  @param out Receives a non-null cell.
 *  @param valid Receives whether the cell has a value.
 *  @return DATAMUNGE_OK or a column-access status. */
static datamunge_status frame_number(const datamunge_dstruct_ColumnView* column, datamunge_text name,
    size_t i, double* out, int* valid) {
  if (column->is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame column has wrong type, expected numeric: %.*s",
                           (int)name.size, name.data ? name.data : "");
  if (i >= column->size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
  *valid = !column->valid || column->valid[i];
  if (*valid) {
    if (!column->numbers) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: missing numeric column storage");
    *out = column->numbers[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Identifies groups that represent at least one trial or have missing trial counts.
 *  @param formula Parsed formula naming the response.
 *  @param frame Borrowed original frame.
 *  @param trials,trials_name Trials column and its name.
 *  @param rows Receives retained original row indices.
 *  @param count Receives the number retained.
 *  @return DATAMUNGE_OK or a grouped validation status. */
static datamunge_status retain_groups(const datamunge_stats_Formula* formula, const datamunge_stats_FormulaFrame* frame,
    const datamunge_dstruct_ColumnView* trials, datamunge_text trials_name, size_t* rows, size_t* count) {
  const datamunge_dstruct_ColumnView* response = frame_column(frame, formula->response_name);
  if (!response || response->is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: grouped success counts require a numeric response column");
  *count = 0;
  for (size_t i = 0; i < frame->nrows; ++i) {
    double value = 0;
    int valid = 0;
    DATAMUNGE_TRY(frame_number(trials, trials_name, i, &value, &valid));
    if (valid && value == 0) {
      DATAMUNGE_TRY(frame_number(response, formula->response_name, i, &value, &valid));
      if (valid && value != 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: zero trials require zero successes");
    } else {
      rows[(*count)++] = i;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Releases the owned arrays of a compacted formula frame.
 *  @param columns Owned column views.
 *  @param count Number of views. */
static void compact_columns_free(datamunge_dstruct_ColumnView* columns, size_t count) {
  if (!columns) return;
  for (size_t j = 0; j < count; ++j) {
    datamunge_free((void*)columns[j].numbers);
    datamunge_free((void*)columns[j].strings);
    datamunge_free((void*)columns[j].valid);
  }
  datamunge_free(columns);
}

/** @brief Compacts one source column, retaining validity and borrowing string bytes.
 *  @param source Original column.
 *  @param rows,n Original row indices and their count.
 *  @param column Receives compacted arrays.
 *  @return DATAMUNGE_OK or a storage or indexing error. */
static datamunge_status compact_column(const datamunge_dstruct_ColumnView* source, const size_t* rows,
    size_t n, datamunge_dstruct_ColumnView* column) {
  double* numbers = source->numbers ? datamunge_calloc(n, sizeof *numbers) : NULL;
  datamunge_text* strings = source->strings ? datamunge_calloc(n, sizeof *strings) : NULL;
  unsigned char* valid = source->valid ? datamunge_calloc(n, sizeof *valid) : NULL;
  *column = (datamunge_dstruct_ColumnView){source->is_string, n, numbers, strings, valid};
  if ((source->numbers && !numbers) || (source->strings && !strings) || (source->valid && !valid))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: cannot allocate compacted group columns");
  for (size_t i = 0; i < n; ++i) {
    const size_t row = rows[i];
    if (row >= source->size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
    if (valid) {
      valid[i] = source->valid[row];
      if (!valid[i]) continue;
    }
    if (numbers) numbers[i] = source->numbers[row];
    if (strings) strings[i] = source->strings[row];
  }
  return DATAMUNGE_OK;
}

/** @brief Collects the response and effective weights for the original retained rows.
 *  @param model Receives row indices, response and any effective weights.
 *  @param n Number of retained rows.
 *  @param raw Retained original outcomes.
 *  @param group_rows Optional mapping from the compacted frame to the original rows.
 *  @param family Response family.
 *  @param trials,trials_name,counts Source trial column, name and retained-count destination.
 *  @param weights,weights_name,row_weights Source weight column, name and retained-weight destination.
 *  @return DATAMUNGE_OK or a row validation status. */
static datamunge_status formula_responses(datamunge_stats_GLMFormulaFit* model, size_t n,
    const double* raw, const size_t* group_rows, datamunge_stats_GLMFamily family,
    const datamunge_dstruct_ColumnView* trials, const datamunge_text* trials_name, double* counts,
    const datamunge_dstruct_ColumnView* weights, const datamunge_text* weights_name, double* row_weights) {
  for (size_t i = 0; i < n; ++i) {
    const size_t row = group_rows ? group_rows[model->fitted_rows[i]] : model->fitted_rows[i];
    double count = 1, weight = 1, prior = 1;
    int valid = 0;
    if (trials) {
      DATAMUNGE_TRY(frame_number(trials, *trials_name, row, &count, &valid));
      if (!valid) count = 0;
      counts[i] = count;
    }
    DATAMUNGE_TRY(validate_response(family, trials != NULL, raw[i], count));
    if (weights) {
      DATAMUNGE_TRY(frame_number(weights, *weights_name, row, &weight, &valid));
      if (!valid) weight = 0;
      row_weights[i] = weight;
    }
    DATAMUNGE_TRY(effective_weight(weight, count, &prior));
    if (model->prior_weights) model->prior_weights[i] = prior;
    model->response[i] = raw[i] / count;
    model->fitted_rows[i] = row;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_fit_formula(const datamunge_stats_Formula* formula,
    const datamunge_stats_FormulaFrame* frame, const datamunge_stats_GLMOptions* options,
    const datamunge_text* trials_name, const datamunge_text* weights_name, datamunge_stats_GLMFormulaFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: missing formula fit output");
  *out = (datamunge_stats_GLMFormulaFit){0};
  datamunge_stats_GLMOptions opt = options ? *options : datamunge_stats_GLMOptions_default();
  DATAMUNGE_TRY(check_options(&opt, trials_name != NULL));
  if (!formula || !frame || frame->first_row || (frame->ncols && (!frame->names || !frame->columns)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: expected a complete formula frame");
  const datamunge_dstruct_ColumnView* trials = trials_name ? frame_column(frame, *trials_name) : NULL;
  const datamunge_dstruct_ColumnView* weights = weights_name ? frame_column(frame, *weights_name) : NULL;
  if (trials_name && !trials)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: trials column not found: %.*s",
        (int)trials_name->size, trials_name->data ? trials_name->data : "");
  if (weights_name && !weights)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: weights column not found: %.*s",
        (int)weights_name->size, weights_name->data ? weights_name->data : "");

  datamunge_stats_FormulaFrame filtered = *frame;
  datamunge_dstruct_ColumnView* columns = NULL;
  size_t* group_rows = NULL;
  datamunge_stats_GLMFormulaFit model = {0};
  double *raw = NULL, *counts = NULL, *row_weights = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (trials) {
    group_rows = datamunge_calloc(frame->nrows, sizeof *group_rows);
    if (!group_rows) goto no_memory;
    status = retain_groups(formula, frame, trials, *trials_name, group_rows, &filtered.nrows);
    if (status != DATAMUNGE_OK) goto done;
    if (filtered.nrows != frame->nrows) {
      columns = datamunge_calloc(frame->ncols, sizeof *columns);
      if (!columns) goto no_memory;
      for (size_t j = 0; j < frame->ncols; ++j) {
        status = compact_column(&frame->columns[j], group_rows, filtered.nrows, &columns[j]);
        if (status != DATAMUNGE_OK) goto done;
      }
      filtered.columns = columns;
    }
  }
  status = datamunge_stats_formula_resolve(formula, &filtered, DATAMUNGE_STATS_RESPONSE_NUMERIC, 0, NULL, 0, &model.design);
  if (status != DATAMUNGE_OK) goto done;
  size_t n;
  status = datamunge_stats_DesignInfo_build_matrix(&model.design, &filtered, 1, &model.design_matrix, &raw,
      &model.fitted_rows, &n);
  if (status != DATAMUNGE_OK) goto done;
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(model.design_matrix, n, model.design.coefficient_count);
  status = check_design_values(design, trials != NULL);
  if (status != DATAMUNGE_OK) goto done;
  model.response = datamunge_calloc(n, sizeof(double));
  if (trials) counts = datamunge_calloc(n, sizeof(double));
  if (weights) row_weights = datamunge_calloc(n, sizeof(double));
  if (trials || weights) model.prior_weights = datamunge_calloc(n, sizeof(double));
  if (!model.response || (trials && !counts) || (weights && !row_weights) ||
      ((trials || weights) && !model.prior_weights))
    goto no_memory;
  status = formula_responses(&model, n, raw, columns ? group_rows : NULL, opt.family,
      trials, trials_name, counts, weights, weights_name, row_weights);
  if (status != DATAMUNGE_OK) goto done;
  opt.has_intercept = model.design.has_intercept;
  status = datamunge_stats_glm_fit(design, datamunge_cvec_f64_of(raw, n),
      datamunge_cvec_f64_of(row_weights, weights ? n : 0), datamunge_cvec_f64_of(counts, trials ? n : 0), &opt, &model.fit);
  goto done;

no_memory:
  status = datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: formula fit allocation failed");
done:
  datamunge_free(raw);
  datamunge_free(counts);
  datamunge_free(row_weights);
  datamunge_free(group_rows);
  compact_columns_free(columns, frame->ncols);
  if (status == DATAMUNGE_OK)
    *out = model;
  else
    datamunge_stats_GLMFormulaFit_clear(&model);
  return status;
}

/** @brief Checks an output view shape, allowing absent storage for an empty view.
 *  @param v Mutable output.
 *  @param n Expected length.
 *  @return Nonzero for a valid view. */
static int vector_output(datamunge_vec_f64 v, size_t n) {
  return v.size == n && (!n || v.data);
}

/** @brief Computes the normal or t critical value for a two-sided confidence interval.
 *  @param family Response family.
 *  @param df Residual degrees of freedom.
 *  @param level Confidence level.
 *  @param out Receives the critical value.
 *  @return DATAMUNGE_OK or an input or distribution error. */
static datamunge_status critical_value(datamunge_stats_GLMFamily family, size_t df, double level, double* out) {
  if (!(level > 0 && level < 1) || !isfinite(level))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: confidence level must be finite and in (0,1)");
  const double p = 1.0 - (1.0 - level) / 2.0;
  return fixed_dispersion(family) ? datamunge_random_normal_quantile(p, 0, 1, out) :
                                   datamunge_random_student_t_quantile(p, (double)df, out);
}

datamunge_status datamunge_stats_glm_coefficient_intervals(datamunge_cvec_f64 coefficients, datamunge_cvec_f64 se,
    datamunge_stats_GLMFamily family, size_t df, double level, datamunge_vec_f64 lower, datamunge_vec_f64 upper) {
  const size_t n = coefficients.size;
  if (se.size != n || (n && (!coefficients.data || !se.data)) || !vector_output(lower, n) || !vector_output(upper, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: coefficient interval shapes must match");
  double crit;
  DATAMUNGE_TRY(critical_value(family, df, level, &crit));
  for (size_t j = 0; j < n; ++j) {
    const double beta = datamunge_cvec_f64_get(coefficients, j), margin = crit * datamunge_cvec_f64_get(se, j);
    *datamunge_vec_f64_at(lower, j) = beta - margin;
    *datamunge_vec_f64_at(upper, j) = beta + margin;
  }
  return DATAMUNGE_OK;
}

/** @brief Back-transforms one mean interval, using unbounded upper limits for Gamma near zero.
 *  @param row Query row.
 *  @param eta Fitted linear predictor.
 *  @param mu Fitted mean.
 *  @param se Link-scale standard error.
 *  @param crit Reference critical value.
 *  @param family Response family.
 *  @param link Binomial link.
 *  @param interval Output interval views. */
static void mean_interval(size_t row, double eta, double mu, double se, double crit,
                          datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link,
                          const datamunge_stats_GLMMeanInterval* interval) {
  const double lo_eta = eta - crit * se, hi_eta = eta + crit * se;
  double abs_derivative, lo, hi;
  if (family == DATAMUNGE_STATS_GLM_GAMMA) {
    abs_derivative = mu * mu;
    lo = 1.0 / hi_eta;
    hi = lo_eta > 0 ? 1.0 / lo_eta : INFINITY;
  } else {
    abs_derivative = fabs(datamunge_stats_glm_mean_derivative(family, eta, mu, link));
    lo = datamunge_stats_glm_inverse_link(family, lo_eta, link);
    hi = datamunge_stats_glm_inverse_link(family, hi_eta, link);
  }
  if (lo > hi) {
    const double tmp = lo;
    lo = hi;
    hi = tmp;
  }
  *datamunge_vec_f64_at(interval->se, row) = abs_derivative * se;
  *datamunge_vec_f64_at(interval->lower, row) = lo;
  *datamunge_vec_f64_at(interval->upper, row) = hi;
}

datamunge_status datamunge_stats_glm_predict(datamunge_cmat_f64 design, datamunge_cvec_f64 coefficients,
    datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link, datamunge_vec_f64 means,
    const datamunge_stats_GLMMeanInterval* interval) {
  const size_t n = design.rows, p = design.cols;
  if (coefficients.size != p || (p && !coefficients.data) || (n && p && !design.data) || !vector_output(means, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query design and coefficient shapes must match");
  double* eta = NULL;
  if (interval) {
    const datamunge_cmat_f64 info = interval->information_inverse;
    if (info.rows != p || info.cols != p || (p && !info.data) || !vector_output(interval->se, n) ||
        !vector_output(interval->lower, n) || !vector_output(interval->upper, n))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query interval shapes must match");
    if (n) {
      eta = datamunge_calloc(n, sizeof(double));
      if (!eta) return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: allocation failed");
    }
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    double s = 0;
    for (size_t j = 0; j < p; ++j) {
      const double x = datamunge_cmat_f64_get(design, i, j);
      if (!isfinite(x)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query design must be finite");
        goto done;
      }
      s += x * datamunge_cvec_f64_get(coefficients, j);
    }
    if (!isfinite(s) || (family == DATAMUNGE_STATS_GLM_GAMMA && s <= 0)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query outside the finite link domain");
      goto done;
    }
    const double mean = datamunge_stats_glm_inverse_link(family, s, link);
    if (!isfinite(mean)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query mean overflow");
      goto done;
    }
    *datamunge_vec_f64_at(means, i) = mean;
    if (eta) eta[i] = s;
  }
  if (interval) {
    double crit;
    status = critical_value(family, interval->df, interval->level, &crit);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) {
      const double q = interval->dispersion * quadratic_form(design, i, interval->information_inverse);
      mean_interval(i, eta[i], *datamunge_vec_f64_at(means, i), sqrt(q > 0 ? q : 0), crit, family, link, interval);
    }
  }
done:
  datamunge_free(eta);
  return status;
}

/** @brief Writes compact predictions in original row order, filling omissions with quiet NaN.
 *  @param out Writable original-row view.
 *  @param compact,rows Predicted values and their original row indices.
 *  @param count Number of predicted values. */
static void aligned_prediction(datamunge_vec_f64 out, const double* compact, const size_t* rows, size_t count) {
  for (size_t i = 0; i < out.size; ++i)
    *datamunge_vec_f64_at(out, i) = fabs(NAN);
  for (size_t i = 0; i < count; ++i)
    *datamunge_vec_f64_at(out, rows[i]) = compact[i];
}

datamunge_status datamunge_stats_glm_predict_formula(const datamunge_stats_DesignInfo* design,
    const datamunge_stats_FormulaFrame* frame, datamunge_cvec_f64 coefficients, datamunge_stats_GLMFamily family,
    datamunge_stats_GLMBinomialLink link, datamunge_vec_f64 means, const datamunge_stats_GLMMeanInterval* interval) {
  if (!design || !frame || frame->first_row || !vector_output(means, frame->nrows))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query design and coefficient shapes must match");
  if (interval) {
    if (!(interval->level > 0 && interval->level < 1) || !isfinite(interval->level))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: confidence level must be finite and in (0,1)");
    if (!vector_output(interval->se, frame->nrows) || !vector_output(interval->lower, frame->nrows) ||
        !vector_output(interval->upper, frame->nrows))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: query interval shapes must match");
  }
  if (design->categorical_count)
    DATAMUNGE_TRY(datamunge_stats_formula_validate_levels(frame, datamunge_text_of("GLM::predict"),
        design->categorical_levels, design->categorical_count));
  double *query = NULL, *response = NULL;
  size_t *rows = NULL, n;
  DATAMUNGE_TRY(datamunge_stats_DesignInfo_build_matrix(design, frame, 0, &query, &response, &rows, &n));
  const size_t p = design->column_count + (design->has_intercept != 0);
  double* compact = datamunge_calloc(n, (interval ? 4 : 1) * sizeof(double));
  datamunge_status status;
  if (!compact) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: allocation failed");
  } else {
    datamunge_stats_GLMMeanInterval partial;
    if (interval) {
      partial = *interval;
      partial.se = datamunge_vec_f64_of(compact + n, n);
      partial.lower = datamunge_vec_f64_of(compact + 2 * n, n);
      partial.upper = datamunge_vec_f64_of(compact + 3 * n, n);
    }
    status = datamunge_stats_glm_predict(datamunge_cmat_f64_of(query, n, p), coefficients, family, link,
        datamunge_vec_f64_of(compact, n), interval ? &partial : NULL);
    if (status == DATAMUNGE_OK) {
      aligned_prediction(means, compact, rows, n);
      if (interval) {
        aligned_prediction(interval->se, partial.se.data, rows, n);
        aligned_prediction(interval->lower, partial.lower.data, rows, n);
        aligned_prediction(interval->upper, partial.upper.data, rows, n);
      }
    }
  }
  datamunge_free(compact);
  datamunge_free(query);
  datamunge_free(response);
  datamunge_free(rows);
  return status;
}

datamunge_status datamunge_stats_glm_working_state(datamunge_cmat_f64 design, datamunge_cvec_f64 response,
    datamunge_cvec_f64 prior, datamunge_cvec_f64 coefficients, datamunge_stats_GLMFamily family,
    datamunge_stats_GLMBinomialLink link, datamunge_stats_GLMWorkingState out) {
  const size_t n = design.rows, p = design.cols;
  if ((n && p && !design.data) || response.size != n || (n && !response.data) ||
      (prior.size && (prior.size != n || !prior.data)) || (coefficients.size && (coefficients.size != p || !coefficients.data)) ||
      !vector_output(out.mu, n) || !vector_output(out.eta, n) || !vector_output(out.weight, n) || !vector_output(out.z, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: working data views must match the design");
  for (size_t i = 0; i < n; ++i) {
    const double wi = prior.size ? datamunge_cvec_f64_get(prior, i) : 1;
    const double y = datamunge_cvec_f64_get(response, i);
    double mu, eta = 0;
    if (coefficients.size) {
      for (size_t j = 0; j < p; ++j)
        eta += datamunge_cmat_f64_get(design, i, j) * datamunge_cvec_f64_get(coefficients, j);
      mu = datamunge_stats_glm_inverse_link(family, eta, link);
    } else {
      mu = datamunge_stats_glm_initial_mean(family, y, wi);
      DATAMUNGE_TRY(datamunge_stats_glm_link(family, mu, link, &eta));
    }
    const double gp = datamunge_stats_glm_working_derivative(family, eta, mu, link);
    *datamunge_vec_f64_at(out.mu, i) = mu;
    *datamunge_vec_f64_at(out.eta, i) = eta;
    *datamunge_vec_f64_at(out.weight, i) = wi / (gp * gp * datamunge_stats_glm_variance(family, mu));
    *datamunge_vec_f64_at(out.z, i) = eta + (y - mu) * gp;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_binomial_score(datamunge_cvec_f64 response, datamunge_cvec_f64 probability,
    double threshold, double out[3]) {
  if (!(threshold > 0 && threshold < 1) || !isfinite(threshold))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM::binomial_score: threshold must be in (0,1)");
  if (!out || response.size != probability.size || (response.size && (!response.data || !probability.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: score responses and probabilities must match");
  double correct = 0, brier = 0, loss = 0;
  for (size_t i = 0; i < response.size; ++i) {
    const double y = datamunge_cvec_f64_get(response, i), p = datamunge_cvec_f64_get(probability, i);
    DATAMUNGE_TRY(datamunge_stats_glm_validate_response(DATAMUNGE_STATS_GLM_BINOMIAL, y));
    correct += (p >= threshold) == (y == 1.0);
    const double diff = p - y;
    brier += diff * diff;
    loss -= y * log(p) + (1 - y) * log1p(-p);
  }
  const double n = (double)response.size;
  out[0] = correct / n;
  out[1] = brier / n;
  out[2] = loss / n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_binomial_score_formula(const datamunge_stats_DesignInfo* design,
    const datamunge_stats_FormulaFrame* frame, datamunge_cvec_f64 coefficients, datamunge_stats_GLMBinomialLink link,
    double threshold, size_t* count, double scores[3]) {
  if (!(threshold > 0 && threshold < 1) || !isfinite(threshold))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM::binomial_score: threshold must be in (0,1)");
  if (!design || !frame || frame->first_row || !count || !scores)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: score responses and probabilities must match");
  if (design->categorical_count)
    DATAMUNGE_TRY(datamunge_stats_formula_validate_levels(frame, datamunge_text_of("GLM::predict"),
        design->categorical_levels, design->categorical_count));
  double *matrix = NULL, *response = NULL;
  size_t* rows = NULL;
  size_t n;
  DATAMUNGE_TRY(datamunge_stats_DesignInfo_build_matrix(design, frame, 1, &matrix, &response, &rows, &n));
  datamunge_free(matrix);

  double* means = datamunge_calloc(frame->nrows, sizeof(double));
  datamunge_status status;
  if (!means) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: score allocation failed");
  } else {
    status = datamunge_stats_glm_predict_formula(design, frame, coefficients, DATAMUNGE_STATS_GLM_BINOMIAL, link,
        datamunge_vec_f64_of(means, frame->nrows), NULL);
    if (status == DATAMUNGE_OK) {
      /* The retained row indices are increasing, so each source is still intact. */
      for (size_t i = 0; i < n; ++i)
        means[i] = means[rows[i]];
      status = datamunge_stats_glm_binomial_score(datamunge_cvec_f64_of(response, n),
          datamunge_cvec_f64_of(means, n), threshold, scores);
      if (status == DATAMUNGE_OK) *count = n;
    }
  }
  datamunge_free(means);
  datamunge_free(rows);
  datamunge_free(response);
  return status;
}

const char* datamunge_stats_glm_family_name(datamunge_stats_GLMFamily family) {
  switch (family) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN: return "gaussian";
    case DATAMUNGE_STATS_GLM_BINOMIAL: return "binomial";
    case DATAMUNGE_STATS_GLM_POISSON: return "poisson";
    case DATAMUNGE_STATS_GLM_GAMMA: return "Gamma";
  }
  return "unknown";
}

const char* datamunge_stats_glm_link_name(datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link) {
  switch (family) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN: return "identity";
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      if (link == DATAMUNGE_STATS_GLM_PROBIT) return "probit";
      if (link == DATAMUNGE_STATS_GLM_CLOGLOG) return "cloglog";
      return "logit";
    case DATAMUNGE_STATS_GLM_POISSON: return "log";
    case DATAMUNGE_STATS_GLM_GAMMA: return "inverse";
  }
  return "unknown";
}

/** @brief Copies and sorts standardized or deviance residuals for reporting.
 *  @param residuals Borrowed residual vector.
 *  @return Owned sorted buffer, or NULL on allocation failure. */
static double* sorted_residuals(datamunge_cvec_f64 residuals) {
  double* sorted = datamunge_calloc(residuals.size, sizeof(double));
  if (!sorted) return NULL;
  for (size_t i = 0; i < residuals.size; ++i) sorted[i] = datamunge_cvec_f64_get(residuals, i);
  diagnostic_sort(sorted, residuals.size);
  return sorted;
}

/** @brief Evaluates the original type-7 interpolation on a nonempty sorted sample.
 *  @param sorted,n Sorted residuals and count.
 *  @param probability Probability in [0,1].
 *  @return Interpolated quantile. */
static double quantile_type7(const double* sorted, size_t n, double probability) {
  if (n == 1) return sorted[0];
  const double h = ((double)n - 1) * probability;
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : lo;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

/** @brief Appends a statistic with the established display widths and precision.
 *  @param text Destination report.
 *  @param value Numeric result.
 *  @param width,digits Minimum display width and fixed precision. */
static void append_stat(datamunge_text_buffer* text, double value, int width, int digits) {
  if (isnan(value))
    datamunge_text_appendf(text, "%*s", width, "NaN");
  else if (isinf(value))
    datamunge_text_appendf(text, "%*s", width, value > 0 ? "Inf" : "-Inf");
  else if (value != 0 && (fabs(value) >= 1e6 || fabs(value) < 1e-4))
    datamunge_text_appendf(text, "%*.3e", width, value);
  else
    datamunge_text_appendf(text, "%*.*f", width, digits, value);
}

/** @brief Labels a p-value using the established R-style significance thresholds.
 *  @param value Reference probability.
 *  @return Static significance marker. */
static const char* significance_code(double value) {
  if (value < .001) return "***";
  if (value < .01) return "**";
  if (value < .05) return "*";
  if (value < .1) return ".";
  return "";
}

/** @brief Appends coefficient rows, preserving labels as byte strings.
 *  @param text Destination report.
 *  @param view Borrowed model values.
 *  @param fixed Nonzero for fixed dispersion and Wald z statistics. */
static void append_coefficients(datamunge_text_buffer* text, const datamunge_stats_GLMSummaryView* view, int fixed) {
  datamunge_text_appendf(text, "Coefficients:\n%16s%11s %11s %9s %11s\n", "", "Estimate", "Std. Error",
      fixed ? "z value" : "t value", fixed ? "Pr(>|z|)" : "Pr(>|t|)");
  for (size_t j = 0; j < view->coefficients.size; ++j) {
    const datamunge_text name = view->names[j];
    datamunge_text_append(text, name);
    if (name.size < 16) datamunge_text_appendf(text, "%*s", (int)(16 - name.size), "");
    append_stat(text, datamunge_cvec_f64_get(view->coefficients, j), 11, 5);
    datamunge_text_append(text, datamunge_text_of(" "));
    append_stat(text, datamunge_cvec_f64_get(view->standard_errors, j), 11, 5);
    datamunge_text_append(text, datamunge_text_of(" "));
    append_stat(text, datamunge_cvec_f64_get(view->statistics, j), 9, 4);
    const double p = datamunge_cvec_f64_get(view->p_values, j);
    datamunge_text_appendf(text, p < 1e-4 ? " %11.3e %s\n" : " %11.4f %s\n", p, significance_code(p));
  }
  datamunge_text_append(text, datamunge_text_of(
      "---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n\n"));
}

/** @brief Appends the residual summary and parameter diagnostics to a valid report.
 *  @param text Destination report.
 *  @param view Borrowed model values.
 *  @param sorted Sorted deviance residuals. */
static void append_report(datamunge_text_buffer* text, const datamunge_stats_GLMSummaryView* view, const double* sorted) {
  const size_t n = view->deviance_residuals.size, p = view->coefficients.size;
  datamunge_text_append(text, datamunge_text_of("Call:\nglm(formula = "));
  datamunge_text_append(text, view->formula);
  datamunge_text_appendf(text, ", family = %s(link = \"%s\"))\n\n",
      datamunge_stats_glm_family_name(view->family), datamunge_stats_glm_link_name(view->family, view->link));
  datamunge_text_append(text, datamunge_text_of("Deviance Residuals:\n     Min       1Q   Median       3Q      Max\n"));
  const double residuals[] = {sorted[0], quantile_type7(sorted, n, .25), quantile_type7(sorted, n, .5),
      quantile_type7(sorted, n, .75), sorted[n - 1]};
  for (size_t i = 0; i < 5; ++i) {
    if (i) datamunge_text_append(text, datamunge_text_of(" "));
    append_stat(text, residuals[i], i ? 8 : 9, 4);
  }
  datamunge_text_append(text, datamunge_text_of("\n\n"));
  const int fixed = view->family == DATAMUNGE_STATS_GLM_BINOMIAL || view->family == DATAMUNGE_STATS_GLM_POISSON;
  append_coefficients(text, view, fixed);
  if (!fixed) {
    datamunge_text_append(text, datamunge_text_of("(Dispersion parameter estimated: "));
    append_stat(text, view->dispersion, 0, 4);
    datamunge_text_append(text, datamunge_text_of(")\n\n"));
  }
  datamunge_text_append(text, datamunge_text_of("    Null deviance: "));
  append_stat(text, view->null_deviance, 0, 4);
  datamunge_text_appendf(text, "  on %zu  degrees of freedom\nResidual deviance: ", n - (view->has_intercept != 0));
  append_stat(text, view->deviance, 0, 4);
  datamunge_text_appendf(text, "  on %zu  degrees of freedom\nAIC: ", n - p);
  append_stat(text, view->aic, 0, 4);
  datamunge_text_appendf(text, "\nIRLS iterations: %zu; converged: %s\n", view->iterations, view->converged ? "yes" : "no");
  if (view->boundary)
    datamunge_text_append(text, datamunge_text_of("Warning: fitted probabilities near 0 or 1; check for separation.\n"));
}

datamunge_status datamunge_stats_glm_summary(const datamunge_stats_GLMSummaryView* view, char** out, size_t* size) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: missing summary output");
  *out = NULL;
  if (size) *size = 0;
  if (!view || !view->deviance_residuals.size || !view->deviance_residuals.data ||
      !view->coefficients.size || view->coefficients.size > view->deviance_residuals.size ||
      !view->names || !view->coefficients.data || !view->standard_errors.data || !view->statistics.data ||
      !view->p_values.data || view->standard_errors.size != view->coefficients.size ||
      view->statistics.size != view->coefficients.size || view->p_values.size != view->coefficients.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: summary arrays must match the fit");
  double* sorted = sorted_residuals(view->deviance_residuals);
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: summary allocation failed");
  datamunge_text_buffer text = {0};
  append_report(&text, view, sorted);
  datamunge_free(sorted);
  const size_t length = text.size;
  DATAMUNGE_TRY(datamunge_text_take(&text, out));
  if (size) *size = length;
  return DATAMUNGE_OK;
}

/** @brief Labels for the standard diagnostic scatter panels. */
typedef struct DiagnosticText {
  const char* series; /**< Legend label. */
  const char* title;  /**< Plot title. */
  const char* x;      /**< Horizontal axis label. */
  const char* y;      /**< Vertical axis label. */
} DiagnosticText;

/** @brief Builds horizontal and vertical series, packing strided borrowed inputs when needed.
 *  @param kind Diagnostic panel.
 *  @param x,residuals Borrowed series.
 *  @param horizontal,vertical Receives contiguous plotting series.
 *  @param sx,sy Receives any allocated series for the caller to free.
 *  @return DATAMUNGE_OK or a quantile or allocation error. */
static datamunge_status diagnostic_coordinates(datamunge_stats_GLMDiagnostic kind, datamunge_cvec_f64 x,
    datamunge_cvec_f64 residuals, const double** horizontal, const double** vertical, double** sx, double** sy) {
  const size_t n = residuals.size;
  *horizontal = x.data;
  *vertical = residuals.data;
  if (kind == DATAMUNGE_STATS_GLM_NORMAL_QQ || x.stride != 1) {
    *sx = datamunge_calloc(n, sizeof(double));
    if (!*sx) return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: diagnostic allocation failed");
    *horizontal = *sx;
    if (kind == DATAMUNGE_STATS_GLM_NORMAL_QQ) {
      for (size_t i = 0; i < n; ++i)
        DATAMUNGE_TRY(datamunge_random_normal_quantile(((double)i + .5) / (double)n, 0, 1, &(*sx)[i]));
    } else {
      for (size_t i = 0; i < n; ++i) (*sx)[i] = datamunge_cvec_f64_get(x, i);
    }
  }
  if (kind == DATAMUNGE_STATS_GLM_NORMAL_QQ) {
    *sy = sorted_residuals(residuals);
    if (!*sy) return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: diagnostic allocation failed");
    *vertical = *sy;
  } else if (kind == DATAMUNGE_STATS_GLM_SCALE_LOCATION || residuals.stride != 1) {
    *sy = datamunge_calloc(n, sizeof(double));
    if (!*sy) return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM: diagnostic allocation failed");
    *vertical = *sy;
    for (size_t i = 0; i < n; ++i) {
      const double r = datamunge_cvec_f64_get(residuals, i);
      (*sy)[i] = kind == DATAMUNGE_STATS_GLM_SCALE_LOCATION ? sqrt(fabs(r)) : r;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_diagnostic(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_GLMDiagnostic diagnostic, datamunge_cvec_f64 x, datamunge_cvec_f64 residuals) {
  static const DiagnosticText labels[] = {
      {"deviance residuals", "Residuals vs Fitted", "Fitted values", "Residuals"},
      {"standardized deviance residuals", "Normal Q-Q", "Theoretical Quantiles", "Standardized residuals"},
      {"sqrt(|standardized residuals|)", "Scale-Location", "Fitted values", "sqrt(|Standardized residuals|)"},
      {"standardized residuals", "Residuals vs Leverage", "Leverage", "Standardized residuals"}
  };
  if (!plot || !plot->vt || (unsigned)diagnostic > DATAMUNGE_STATS_GLM_RESIDUALS_VS_LEVERAGE ||
      !residuals.data || (diagnostic != DATAMUNGE_STATS_GLM_NORMAL_QQ && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: invalid diagnostic plot inputs");
  const size_t n = residuals.size;
  DATAMUNGE_TRY(datamunge_plot_require_xy(diagnostic == DATAMUNGE_STATS_GLM_NORMAL_QQ ? n : x.size, n, "RPlot::points"));
  const DiagnosticText* text = &labels[diagnostic];
  const double *horizontal, *vertical;
  double *sx = NULL, *sy = NULL;
  datamunge_status status = diagnostic_coordinates(diagnostic, x, residuals, &horizontal, &vertical, &sx, &sy);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, horizontal, n, vertical, n, datamunge_text_of(text->series),
        (datamunge_plot_RGB){37, 99, 235, 1}, 4);
  datamunge_free(sx);
  datamunge_free(sy);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(text->title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(text->x)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(text->y));
}
