/** @file msm.c
 *  @brief Time-varying inverse probability weights and individual-clustered marginal structural models.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/msm.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include "../base/u64map.h"
#include "balance_impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Person id and original row, for grouping without changing arithmetic order. */
typedef struct PersonRow {
  size_t id;  /**< Person identifier. */
  size_t row; /**< Original row and secondary sort key. */
} PersonRow;

/** @brief Orders person-time records by id, keeping rows of an id in input order.
 *  @param left First record.
 *  @param right Second record.
 *  @return Negative, zero, or positive for the ordering. */
static int compare_person(const void* left, const void* right) {
  const PersonRow* a = left;
  const PersonRow* b = right;
  if (a->id != b->id) return a->id < b->id ? -1 : 1;
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Orders numeric weights for type-7 quantiles.
 *  @param left First double.
 *  @param right Second double.
 *  @return Negative, zero, or positive for the ordering. */
static int compare_weight(const void* left, const void* right) {
  const double a = *(const double*)left, b = *(const double*)right;
  return (a > b) - (a < b);
}

/** @brief Makes an id-sorted row index.
 *  @param id Person identifier for each input row.
 *  @return Owned sorted rows, or NULL on allocation failure. */
static PersonRow* person_order(datamunge_cvec_sz id) {
  PersonRow* rows = datamunge_calloc(id.size, sizeof *rows);
  if (!rows) return NULL;
  for (size_t i = 0; i < id.size; ++i) rows[i] = (PersonRow){datamunge_cvec_sz_get(id, i), i};
  qsort(rows, id.size, sizeof *rows, compare_person);
  return rows;
}

/** @brief Validates a risk set whose person blocks are out of id order.
 *  @param id Person identifiers.
 *  @param event Binary events to validate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
static datamunge_status validate_unordered_events(datamunge_cvec_sz id, datamunge_cvec_i32 event) {
  datamunge_u64map seen;
  datamunge_u64map_init(&seen);
  size_t previous = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < id.size; ++i) {
    const int value = datamunge_cvec_i32_get(event, i);
    if (value != 0 && value != 1) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "longitudinal_weights: events must be 0 or 1");
      break;
    }
    const size_t person = datamunge_cvec_sz_get(id, i);
    if (i == 0 || person != previous) {
      size_t existing;
      int inserted;
      status = datamunge_u64map_emplace(&seen, person, i, &existing, &inserted);
      if (status != DATAMUNGE_OK) break;
      if (!inserted) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
            "longitudinal_weights: each individual's rows must be contiguous");
        break;
      }
      previous = person;
    }
  }
  datamunge_u64map_free(&seen);
  return status;
}

/** @brief Validates events and contiguous person blocks, without an index for monotonic ids.
 *  @param id Person identifiers, nonempty.
 *  @param event Binary events to validate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
static datamunge_status validate_events(datamunge_cvec_sz id, datamunge_cvec_i32 event) {
  size_t previous = datamunge_cvec_sz_get(id, 0);
  int direction = 0;
  for (size_t i = 0; i < id.size; ++i) {
    const int value = datamunge_cvec_i32_get(event, i);
    if (value != 0 && value != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "longitudinal_weights: events must be 0 or 1");
    const size_t person = datamunge_cvec_sz_get(id, i);
    if (person != previous) {
      const int delta = person > previous ? 1 : -1;
      if (direction && delta != direction) return validate_unordered_events(id, event);
      direction = delta;
      previous = person;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Fills risk indicators and the ordered row index of the selected risk set.
 *  @param id Contiguous person identifiers.
 *  @param event Binary events.
 *  @param risk Risk-set rule.
 *  @param mask Receives one for included rows.
 *  @param rows Receives included input row indices.
 *  @return Number of included rows. */
static size_t risk_rows(datamunge_cvec_sz id, datamunge_cvec_i32 event, datamunge_causal_WeightRiskSet risk,
                        uint8_t* mask, size_t* rows) {
  size_t count = 0;
  int seen = 0;
  for (size_t i = 0; i < id.size; ++i) {
    if (i == 0 || datamunge_cvec_sz_get(id, i) != datamunge_cvec_sz_get(id, i - 1)) seen = 0;
    if (risk != DATAMUNGE_CAUSAL_WEIGHT_UNTIL_EVENT || !seen) {
      rows[count++] = i;
      mask[i] = 1;
    }
    seen = seen || datamunge_cvec_i32_get(event, i) == 1;
  }
  return count;
}

/** @brief Fills a selected logistic design with an intercept and standardized columns.
 *  @param x Original covariate matrix.
 *  @param rows Included input row indices.
 *  @param m Number of included rows.
 *  @param design Receives a contiguous row-major matrix.
 *  @param center Receives the means.
 *  @param scale Receives the population SDs, or one for constant columns. */
static void standardized_design(datamunge_cmat_f64 x, const size_t* rows, size_t m,
                                double* design, double* center, double* scale) {
  const size_t p = x.cols + 1;
  for (size_t i = 0; i < m; ++i) design[i * p] = 1;
  for (size_t j = 0; j < x.cols; ++j) {
    double sum = 0, ss = 0;
    for (size_t i = 0; i < m; ++i) sum += datamunge_cmat_f64_get(x, rows[i], j);
    center[j] = sum / (double)m;
    for (size_t i = 0; i < m; ++i) {
      const double d = datamunge_cmat_f64_get(x, rows[i], j) - center[j];
      ss += d * d;
    }
    scale[j] = ss > 0 ? sqrt(ss / (double)m) : 1;
    for (size_t i = 0; i < m; ++i)
      design[i * p + j + 1] = (datamunge_cmat_f64_get(x, rows[i], j) - center[j]) / scale[j];
  }
}

/** @brief Fits one positive-definite normal equation through the shared Cholesky solver.
 *  @param p Dimension of the system.
 *  @param info Symmetric information matrix.
 *  @param lower Scratch for the Cholesky factor.
 *  @param score Right-hand side.
 *  @param step Receives the solution.
 *  @param singular Error text for rank failure.
 *  @return DATAMUNGE_OK or the status of the factorization or solution. */
static datamunge_status solve_step(size_t p, const double* info, double* lower, const double* score, double* step,
                                   const char* singular) {
  int ok;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, p, p), datamunge_mat_f64_of(lower, p, p), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", singular);
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(lower, p, p), ok,
      datamunge_cvec_f64_of(score, p), datamunge_vec_f64_of(step, p));
}

/** @brief Dot product in design-column order.
 *  @param row Contiguous design row.
 *  @param beta Coefficients.
 *  @param p Number of columns.
 *  @return Linear predictor. */
static double predictor(const double* row, const double* beta, size_t p) {
  double eta = 0;
  for (size_t j = 0; j < p; ++j) eta += row[j] * beta[j];
  return eta;
}

/** @brief Evaluates the complete-data binomial deviance of a proposed pooled-logit iterate.
 *  @param event Original binary indicators.
 *  @param rows Selected row indices.
 *  @param m Number of rows.
 *  @param p Number of columns.
 *  @param z Standardized design in selected row order.
 *  @param beta Candidate coefficients.
 *  @param mu Receives fitted means aligned to selected rows.
 *  @return Candidate deviance. */
static double logistic_deviance(datamunge_cvec_i32 event, const size_t* rows, size_t m, size_t p,
                                const double* z, const double* beta, double* mu) {
  double deviance = 0;
  for (size_t r = 0; r < m; ++r) {
    const double eta = predictor(z + r * p, beta, p);
    mu[r] = 1 / (1 + exp(-eta));
    const double pr = datamunge_cvec_i32_get(event, rows[r]) ? mu[r] : 1 - mu[r];
    deviance -= 2 * log(pr < 1e-300 ? 1e-300 : pr);
  }
  return deviance;
}

/** @brief Fits a pooled logit on risk-set rows and scatters fitted means to those rows.
 *  @param event Original binary indicators.
 *  @param x Original design, excluding intercept.
 *  @param rows Risk-set row indices.
 *  @param m Number of risk-set rows.
 *  @param probability Result storage for original rows, initially NaN.
 *  @param beta Zero-initialized coefficient vector; back-transformed on success.
 *  @return DATAMUNGE_OK, an allocation or size error, or a logistic fit status. */
static datamunge_status pooled_logistic(datamunge_cvec_i32 event, datamunge_cmat_f64 x, const size_t* rows,
    size_t m, double* probability, double* beta) {
  if (x.cols >= PTRDIFF_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "longitudinal_weights: design too large");
  const size_t p = x.cols + 1;
  if (m <= p) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "longitudinal_weights: too few rows for a weight model");
  if (m > SIZE_MAX / p) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "longitudinal_weights: design too large");
  double* z = datamunge_calloc(m * p, sizeof(double));
  double* matrix = datamunge_calloc(p * p, 2 * sizeof(double));
  double* small = datamunge_calloc(p, 5 * sizeof(double));
  double* large = datamunge_calloc(m, 2 * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!z || !matrix || !small || !large) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "longitudinal_weights: allocation failed");
    goto done;
  }
  double* lower = matrix + p * p;
  double* center = small;
  double* scale = small + p;
  double* score = small + 2 * p;
  double* step = small + 3 * p;
  double* trial = small + 4 * p;
  double* mu = large;
  double* trial_mu = large + m;
  standardized_design(x, rows, m, z, center, scale);
  for (size_t i = 0; i < m; ++i) mu[i] = .5;
  double deviance = INFINITY;
  int converged = 0;
  for (int it = 0; it < 50 && !converged; ++it) {
    memset(matrix, 0, p * p * sizeof(double));
    memset(score, 0, p * sizeof(double));
    for (size_t r = 0; r < m; ++r) {
      const double w = mu[r] * (1 - mu[r]), resid = datamunge_cvec_i32_get(event, rows[r]) - mu[r];
      const double* row = z + r * p;
      for (size_t a = 0; a < p; ++a) {
        score[a] += row[a] * resid;
        for (size_t b = 0; b <= a; ++b) matrix[a * p + b] += w * row[a] * row[b];
      }
    }
    for (size_t a = 0; a < p; ++a)
      for (size_t b = a + 1; b < p; ++b) matrix[a * p + b] = matrix[b * p + a];
    status = solve_step(p, matrix, lower, score, step,
        "longitudinal_weights: singular weight model (collinear covariates or separation)");
    if (status != DATAMUNGE_OK) goto done;
    double factor = 1, next = 0;
    for (int half = 0; half < 30; ++half) {
      for (size_t a = 0; a < p; ++a) trial[a] = beta[a] + factor * step[a];
      next = logistic_deviance(event, rows, m, p, z, trial, trial_mu);
      if (next <= deviance + 1e-12 * fabs(deviance) || !isfinite(deviance)) break;
      factor /= 2;
    }
    converged = isfinite(deviance) && fabs(deviance - next) < 1e-10 * (fabs(next) + 0.1);
    memcpy(beta, trial, p * sizeof(double));
    double* previous = mu;
    mu = trial_mu;
    trial_mu = previous;
    deviance = next;
  }
  if (!converged) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "longitudinal_weights: logistic weight model did not converge");
    goto done;
  }
  for (size_t r = 0; r < m; ++r) {
    if (mu[r] < 1e-10 || mu[r] > 1 - 1e-10) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "longitudinal_weights: logistic weight model separates the events");
      goto done;
    }
    probability[rows[r]] = mu[r];
  }
  for (size_t j = 1; j < p; ++j) {
    beta[j] /= scale[j - 1];
    beta[0] -= beta[j] * center[j - 1];
  }
done:
  datamunge_free(large);
  datamunge_free(small);
  datamunge_free(matrix);
  datamunge_free(z);
  return status;
}

datamunge_causal_LongitudinalWeightOptions datamunge_causal_LongitudinalWeightOptions_default(void) {
  return (datamunge_causal_LongitudinalWeightOptions){DATAMUNGE_CAUSAL_WEIGHT_UNTIL_EVENT, 1, 0};
}

void datamunge_causal_LongitudinalWeights_clear(datamunge_causal_LongitudinalWeights* result) {
  if (!result) return;
  datamunge_free(result->weights);
  datamunge_free(result->at_risk);
  datamunge_free(result->numerator_coefficients);
  datamunge_free(result->denominator_coefficients);
  *result = (datamunge_causal_LongitudinalWeights){0};
}

/** @brief Exchanges two entries of an in-place order statistic.
 *  @param a First weight.
 *  @param b Second weight. */
static void swap_weight(double* a, double* b) {
  const double old = *a;
  *a = *b;
  *b = old;
}

/** @brief Selects a weight by rank, partitioning the sample around that rank.
 *  @param weights Mutable scratch, with no NaNs.
 *  @param n Number of weights.
 *  @param rank Requested rank.
 *  @return Weight at the rank. */
static double weight_at_rank(double* weights, size_t n, size_t rank) {
  size_t start = 0, end = n;
  // Bound the work on adversarial orders. Three-way partitioning also skips tied blocks.
  for (size_t pass = 0; end - start > 1; ++pass) {
    if (pass == 32) {
      qsort(weights + start, end - start, sizeof(double), compare_weight);
      break;
    }
    double a = weights[start], b = weights[start + (end - start) / 2], c = weights[end - 1];
    if (b < a) swap_weight(&a, &b);
    if (c < b) b = c < a ? a : c;
    size_t low = start, scan = start, high = end;
    while (scan < high) {
      if (weights[scan] < b) swap_weight(weights + low++, weights + scan++);
      else if (weights[scan] > b) swap_weight(weights + scan, weights + --high);
      else ++scan;
    }
    if (rank < low) end = low;
    else if (rank >= high) start = high;
    else break;
  }
  return weights[rank];
}

/** @brief Interpolates a type-7 quantile using the two adjacent ranks.
 *  @param weights Nonempty mutable scratch.
 *  @param n Number of weights.
 *  @param p Probability in [0, 1].
 *  @return Interpolated quantile. */
static double quantile7(double* weights, size_t n, double p) {
  const double h = ((double)n - 1) * p;
  const size_t lo = (size_t)floor(h);
  const double lower = weight_at_rank(weights, n, lo);
  double upper = lower;
  if (lo + 1 < n) {
    upper = weights[lo + 1];
    for (size_t i = lo + 2; i < n; ++i)
      if (weights[i] < upper) upper = weights[i];
  }
  return lower + (h - (double)lo) * (upper - lower);
}

/** @brief Forms per-person cumulative products, weight summaries and optional truncation.
 *  @param id Contiguous person identifiers.
 *  @param event Binary events.
 *  @param options Stabilization and truncation controls.
 *  @param result Result containing the risk set and fitted row probabilities. */
static void cumulative_weights(datamunge_cvec_sz id, datamunge_cvec_i32 event,
    datamunge_causal_LongitudinalWeightOptions options, datamunge_causal_LongitudinalWeights* result) {
  double cumulative = 1;
  for (size_t i = 0; i < id.size; ++i) {
    if (i == 0 || datamunge_cvec_sz_get(id, i) != datamunge_cvec_sz_get(id, i - 1)) cumulative = 1;
    if (result->at_risk[i]) {
      const double pd = result->denominator_probability[i], pn = result->numerator_probability[i];
      cumulative *= datamunge_cvec_i32_get(event, i) ? (options.stabilized ? pn : 1.0) / pd
                                                     : (options.stabilized ? 1 - pn : 1.0) / (1 - pd);
    }
    result->weights[i] = result->truncated[i] = cumulative;
    if (i == 0 || cumulative < result->min) result->min = cumulative;
    if (i == 0 || cumulative > result->max) result->max = cumulative;
    result->mean += cumulative / (double)id.size;
  }
  if (options.truncation > 0) {
    const double lo = quantile7(result->truncated, id.size, options.truncation);
    const double hi = quantile7(result->truncated, id.size, 1 - options.truncation);
    for (size_t i = 0; i < id.size; ++i) {
      const double w = result->weights[i];
      result->truncated[i] = w < lo ? lo : hi < w ? hi : w;
    }
  }
}

datamunge_status datamunge_causal_longitudinal_weights(datamunge_cvec_sz id,
    datamunge_causal_LongitudinalWeightModel model, const datamunge_causal_LongitudinalWeightOptions* options,
    datamunge_causal_LongitudinalWeights* out) {
  const size_t n = id.size;
  const datamunge_causal_LongitudinalWeightOptions opt = options ? *options : datamunge_causal_LongitudinalWeightOptions_default();
  if (!n || !id.data || model.event.size != n || !model.event.data || model.denominator.rows != n ||
      (opt.stabilized && model.numerator.cols && model.numerator.rows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "longitudinal_weights: id, events and covariates must have one entry per row");
  if (!(opt.truncation >= 0 && opt.truncation < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "longitudinal_weights: truncation must lie in [0, 0.5)");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "longitudinal_weights: missing result");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(model.denominator));
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(model.numerator));
  DATAMUNGE_TRY(validate_events(id, model.event));
  if (model.denominator.cols >= PTRDIFF_MAX || (opt.stabilized && model.numerator.cols >= PTRDIFF_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "longitudinal_weights: design too large");
  datamunge_causal_LongitudinalWeights result = {.size = n, .denominator_count = model.denominator.cols + 1,
      .numerator_count = opt.stabilized ? model.numerator.cols + 1 : 0};
  size_t* rows = datamunge_calloc(n, sizeof(size_t));
  result.weights = datamunge_calloc(n, 4 * sizeof(double));
  result.at_risk = datamunge_calloc(n, sizeof(uint8_t));
  result.denominator_coefficients = datamunge_calloc(result.denominator_count, sizeof(double));
  if (opt.stabilized) result.numerator_coefficients = datamunge_calloc(result.numerator_count, sizeof(double));
  datamunge_status status;
  if (!result.weights || !result.at_risk || !rows || !result.denominator_coefficients ||
      (opt.stabilized && !result.numerator_coefficients)) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "longitudinal_weights: allocation failed");
    goto done;
  }
  result.truncated = result.weights + n;
  result.numerator_probability = result.weights + 2 * n;
  result.denominator_probability = result.weights + 3 * n;
  const size_t m = risk_rows(id, model.event, opt.risk_set, result.at_risk, rows);
  for (size_t i = 0; i < n; ++i) {
    result.numerator_probability[i] = !opt.stabilized && result.at_risk[i] ? 1.0 : NAN;
    result.denominator_probability[i] = NAN;
  }
  status = pooled_logistic(model.event, model.denominator, rows, m, result.denominator_probability, result.denominator_coefficients);
  if (status != DATAMUNGE_OK) goto done;
  if (opt.stabilized) {
    status = pooled_logistic(model.event, model.numerator, rows, m, result.numerator_probability, result.numerator_coefficients);
    if (status != DATAMUNGE_OK) goto done;
  }
  cumulative_weights(id, model.event, opt, &result);
done:
  datamunge_free(rows);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_causal_LongitudinalWeights_clear(&result);
  return status;
}

void datamunge_causal_MsmFit_clear(datamunge_causal_MsmFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->covariance);
  *fit = (datamunge_causal_MsmFit){0};
}

/** @brief Prepared outcome estimating equation, with a contiguous design and intercept. */
typedef struct MsmDesign {
  datamunge_cvec_f64 outcome;       /**< Observed responses. */
  datamunge_cvec_f64 weights;       /**< Input row weights. */
  datamunge_causal_MsmFamily family; /**< Outcome model. */
  size_t p;                        /**< Number of coefficients. */
  const double* design;             /**< Contiguous design. */
} MsmDesign;

/** @brief Computes outcome-model information and optionally accumulates scores.
 *  @param data Prepared data and weights.
 *  @param beta Candidate or final coefficients.
 *  @param info Receives the information matrix.
 *  @param score Receives projected score sums, one vector per group.
 *  @param groups Rowwise group indices, or NULL for one shared score vector.
 *  @param count Number of score vectors. */
static void msm_information(MsmDesign data, const double* beta, double* info, double* score,
                            const size_t* groups, size_t count) {
  const size_t p = data.p;
  memset(info, 0, p * p * sizeof(double));
  memset(score, 0, count * p * sizeof(double));
  for (size_t i = 0; i < data.outcome.size; ++i) {
    const double w = datamunge_cvec_f64_get(data.weights, i), y = datamunge_cvec_f64_get(data.outcome, i);
    const double* row = data.design + i * p;
    const double eta = predictor(row, beta, p);
    const double mu = data.family == DATAMUNGE_CAUSAL_MSM_LOGISTIC ? 1 / (1 + exp(-eta)) : eta;
    const double v = data.family == DATAMUNGE_CAUSAL_MSM_LOGISTIC ? mu * (1 - mu) : 1.0;
    double* row_score = score + (groups ? groups[i] : 0) * p;
    for (size_t a = 0; a < p; ++a) {
      row_score[a] += w * row[a] * (y - mu);
      for (size_t b = 0; b < p; ++b) info[a * p + b] += w * v * row[a] * row[b];
    }
  }
}

/** @brief Obtains a cluster index in ascending id order and maps each row to it.
 *  @param id Individual ids, possibly repeated or unsorted.
 *  @param groups Receives the group index of each row.
 *  @param count Receives the number of groups.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
static datamunge_status msm_clusters(datamunge_cvec_sz id, size_t* groups, size_t* count) {
  PersonRow* rows = person_order(id);
  if (!rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "fit_marginal_structural_model: allocation failed");
  *count = 0;
  for (size_t i = 0; i < id.size; ++i) {
    if (!i || rows[i].id != rows[i - 1].id) ++*count;
    groups[rows[i].row] = *count - 1;
  }
  datamunge_free(rows);
  if (*count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: need at least two individuals");
  return DATAMUNGE_OK;
}

/** @brief Computes the cluster sandwich and normal inference.
 *  @param data Prepared model.
 *  @param groups Mapping from row to cluster.
 *  @param confidence Confidence level.
 *  @param info Scratch matrix for the final information.
 *  @param lower Scratch matrix for the Cholesky factor.
 *  @param step Scratch vector for solved cluster scores.
 *  @param fit Receives the covariance and interval fields.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a factorization/distribution status. */
static datamunge_status msm_inference(MsmDesign data, const size_t* groups, double confidence,
                                     double* info, double* lower, double* step, datamunge_causal_MsmFit* fit) {
  const size_t p = fit->size;
  double* scores = datamunge_calloc(fit->clusters * p, sizeof(double));
  if (!scores) return datamunge_error(DATAMUNGE_NO_MEMORY, "fit_marginal_structural_model: allocation failed");
  msm_information(data, fit->coefficients, info, scores, groups, fit->clusters);
  int ok;
  const datamunge_cmat_f64 factor = datamunge_cmat_f64_of(lower, p, p);
  datamunge_status status = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, p, p),
      datamunge_mat_f64_of(lower, p, p), &ok);
  if (status != DATAMUNGE_OK) goto done;
  if (!ok) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_marginal_structural_model: rank-deficient weighted design");
    goto done;
  }
  const double G = (double)fit->clusters;
  for (size_t g = 0; g < fit->clusters; ++g) {
    status = datamunge_linalg_CholeskyDecomposition_solve_f64(factor, ok,
        datamunge_cvec_f64_of(scores + g * p, p), datamunge_vec_f64_of(step, p));
    if (status != DATAMUNGE_OK) goto done;
    for (size_t a = 0; a < p; ++a) {
      fit->standard_errors[a] += step[a] * step[a];
      for (size_t b = 0; b < p; ++b) fit->covariance[a * p + b] += step[a] * step[b] * G / (G - 1);
    }
  }
  double z;
  status = datamunge_random_normal_quantile(0.5 + confidence / 2, 0, 1, &z);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j) {
    const double se = sqrt(fit->standard_errors[j] * G / (G - 1));
    const double beta = fit->coefficients[j];
    const double statistic = beta / se;
    fit->standard_errors[j] = se;
    fit->z_values[j] = statistic;
    double probability;
    status = datamunge_random_normal_cdf(fabs(statistic), 0, 1, &probability);
    if (status != DATAMUNGE_OK) goto done;
    fit->p_values[j] = 2 * (1 - probability);
    fit->lower[j] = beta - z * se;
    fit->upper[j] = beta + z * se;
  }
done:
  datamunge_free(scores);
  return status;
}

datamunge_status datamunge_causal_fit_marginal_structural_model(datamunge_cvec_f64 outcome,
    datamunge_cmat_f64 design, datamunge_cvec_f64 weights, datamunge_cvec_sz id, datamunge_causal_MsmFamily family,
    double confidence, datamunge_causal_MsmFit* out) {
  const size_t n = outcome.size;
  if (!n || weights.size != n || id.size != n || !outcome.data || !weights.data || !id.data ||
      (design.cols && design.rows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: outcome, design, weights and id must match");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: confidence must lie in (0, 1)");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: missing result");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(design));
  for (size_t i = 0; i < n; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i), y = datamunge_cvec_f64_get(outcome, i);
    if (!(w >= 0) || !isfinite(w) || !isfinite(y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: weights must be nonnegative and values finite");
    if (family == DATAMUNGE_CAUSAL_MSM_LOGISTIC && y != 0 && y != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_marginal_structural_model: logistic outcomes must be 0 or 1");
  }
  if (design.cols >= PTRDIFF_MAX || n > SIZE_MAX / (design.cols + 1) ||
      design.cols + 1 > SIZE_MAX / (design.cols + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "fit_marginal_structural_model: design too large");
  const size_t p = design.cols + 1;
  datamunge_causal_MsmFit fit = {.size = p};
  size_t* groups = datamunge_calloc(n, sizeof(size_t));
  double* x = datamunge_calloc(n * p, sizeof(double));
  double* matrix = datamunge_calloc(p * p, 2 * sizeof(double));
  double* work = datamunge_calloc(p, 2 * sizeof(double));
  fit.coefficients = datamunge_calloc(p, 6 * sizeof(double));
  fit.covariance = datamunge_calloc(p * p, sizeof(double));
  datamunge_status status;
  if (!groups || !x || !matrix || !work || !fit.coefficients || !fit.covariance) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "fit_marginal_structural_model: allocation failed");
    goto done;
  }
  double* lower = matrix + p * p;
  double* step = work + p;
  fit.standard_errors = fit.coefficients + p;
  fit.z_values = fit.coefficients + 2 * p;
  fit.p_values = fit.coefficients + 3 * p;
  fit.lower = fit.coefficients + 4 * p;
  fit.upper = fit.coefficients + 5 * p;
  for (size_t i = 0; i < n; ++i) {
    x[i * p] = 1;
    for (size_t j = 1; j < p; ++j) x[i * p + j] = datamunge_cmat_f64_get(design, i, j - 1);
  }
  const MsmDesign data = {outcome, weights, family, p, x};
  for (size_t it = 0; it < 100; ++it) {
    msm_information(data, fit.coefficients, matrix, work, NULL, 1);
    status = solve_step(p, matrix, lower, work, step, "fit_marginal_structural_model: rank-deficient weighted design");
    if (status != DATAMUNGE_OK) goto done;
    double change = 0;
    for (size_t j = 0; j < p; ++j) {
      fit.coefficients[j] += step[j];
      const double relative = fabs(step[j]) / (1 + fabs(fit.coefficients[j]));
      if (relative > change) change = relative;
    }
    fit.iterations = it + 1;
    if (family == DATAMUNGE_CAUSAL_MSM_LINEAR || change < 1e-10) {
      fit.converged = 1;
      break;
    }
  }
  status = msm_clusters(id, groups, &fit.clusters);
  if (status != DATAMUNGE_OK) goto done;
  status = msm_inference(data, groups, confidence, matrix, lower, step, &fit);
done:
  datamunge_free(work);
  datamunge_free(matrix);
  datamunge_free(x);
  datamunge_free(groups);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_causal_MsmFit_clear(&fit);
  return status;
}
