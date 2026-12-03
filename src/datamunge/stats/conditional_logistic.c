/** @file conditional_logistic.c
 *  @brief Exact conditional logistic likelihood by subset-sum recursions, maximized with the
 *         safeguarded Newton solver.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/conditional_logistic.h>

#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define ZERO_MASS (-(long double)INFINITY)

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "conditional_logistic: out of memory");
}

/** @brief One informative matched set. */
typedef struct Stratum {
  long double* x; /**< size x p centred, scaled covariates (negated for control recursion). */
  size_t* rows;   /**< Original rows. */
  bool* selected; /**< Membership in the smaller outcome class. */
  size_t size;    /**< Rows in the set. */
  size_t count;   /**< Cardinality of the selected subset. */
  bool complement; /**< Whether the recursion selects controls. */
} Stratum;

/** @brief Conditional moments of the subsets of one cardinality. */
typedef struct Moments {
  long double log_mass;
  long double* mean;       /**< p */
  long double* covariance; /**< p x p (lower triangle used) */
} Moments;

/** @brief Shared state of the likelihood callbacks. */
typedef struct Model {
  Stratum* groups;
  size_t ngroups;
  size_t p;
  size_t max_size;     /**< Largest stratum. */
  size_t max_count;    /**< Largest selected count. */
  long double* eta;    /**< max_size */
  long double* delta;  /**< p */
  long double* observed; /**< p */
  Moments* sums;       /**< max_count + 1 */
  long double* score[2];
  long double* info[2];
} Model;

static long double ld_max(long double a, long double b) { return a < b ? b : a; }
static long double ld_min(long double a, long double b) { return b < a ? b : a; }

/** @brief log(e^a + e^b) of nonnegative weights. */
static long double log_add(long double a, long double b) {
  const long double hi = ld_max(a, b);
  return hi == ZERO_MASS ? ZERO_MASS : hi + log1pl(expl(ld_min(a, b) - hi));
}

/** @brief Narrows a finite statistic. */
static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "conditional_logistic: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static void moments_copy(Moments* dst, const Moments* src, size_t p) {
  dst->log_mass = src->log_mass;
  memcpy(dst->mean, src->mean, p * sizeof(long double));
  memcpy(dst->covariance, src->covariance, p * p * sizeof(long double));
}

/** @brief Merges the exclude and include states using their stable relative weights. */
static void add_observation(Moments* exclude, const Moments* prev, const long double* xrow, size_t p, long double eta,
                            long double* delta) {
  const long double included = prev->log_mass + eta;
  if (exclude->log_mass == ZERO_MASS) {
    moments_copy(exclude, prev, p);
    exclude->log_mass = included;
    for (size_t j = 0; j < p; ++j) exclude->mean[j] += xrow[j];
    return;
  }
  const long double relative = expl(-fabsl(exclude->log_mass - included));
  const long double smaller = relative / (1 + relative);
  const long double take = included > exclude->log_mass ? 1 - smaller : smaller;
  const long double omit = included > exclude->log_mass ? smaller : 1 - smaller;
  exclude->log_mass = ld_max(exclude->log_mass, included) + log1pl(relative);
  for (size_t j = 0; j < p; ++j) delta[j] = prev->mean[j] + xrow[j] - exclude->mean[j];
  for (size_t j = 0; j < p; ++j) {
    const long double with_row = prev->mean[j] + xrow[j];
    exclude->mean[j] = take > omit ? with_row - omit * delta[j] : exclude->mean[j] + take * delta[j];
    for (size_t k = 0; k <= j; ++k)
      exclude->covariance[j * p + k] =
          omit * exclude->covariance[j * p + k] + take * prev->covariance[j * p + k] + take * omit * delta[j] * delta[k];
  }
}

/** @brief One stratum's logits with the maximum removed. */
static datamunge_status logits(const Stratum* group, size_t p, const long double* beta, long double* out) {
  DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(group->x, group->size, p),
                                                 datamunge_cvec_ld_of(beta, p), datamunge_vec_ld_of(out, group->size)));
  long double maximum = out[0];
  for (size_t i = 1; i < group->size; ++i)
    if (maximum < out[i]) maximum = out[i];
  for (size_t i = 0; i < group->size; ++i) out[i] -= maximum;
  return DATAMUNGE_OK;
}

static datamunge_status model_evaluate(void* user, const long double* beta, size_t d, int slot, long double* value,
                                       const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Model* m = (Model*)user;
  const size_t p = m->p;
  (void)d;
  long double total_value = 0;
  long double* sc = m->score[slot];
  long double* in = m->info[slot];
  memset(sc, 0, p * sizeof(long double));
  memset(in, 0, p * p * sizeof(long double));
  memset(m->delta, 0, p * sizeof(long double));
  for (size_t g = 0; g < m->ngroups; ++g) {
    const Stratum* group = &m->groups[g];
    DATAMUNGE_TRY(logits(group, p, beta, m->eta));
    for (size_t k = 0; k <= group->count; ++k) {
      m->sums[k].log_mass = ZERO_MASS;
      memset(m->sums[k].mean, 0, p * sizeof(long double));
      memset(m->sums[k].covariance, 0, p * p * sizeof(long double));
    }
    m->sums[0].log_mass = 0;
    memset(m->observed, 0, p * sizeof(long double));
    long double selected_eta = 0;
    for (size_t i = 0; i < group->size; ++i) {
      const long double* xrow = group->x + i * p;
      if (group->selected[i]) {
        selected_eta += m->eta[i];
        for (size_t j = 0; j < p; ++j) m->observed[j] += xrow[j];
      }
      const size_t top = group->count < i + 1 ? group->count : i + 1;
      for (size_t k = top; k > 0; --k) add_observation(&m->sums[k], &m->sums[k - 1], xrow, p, m->eta[i], m->delta);
    }
    const Moments* total = &m->sums[group->count];
    total_value += selected_eta - total->log_mass;
    for (size_t j = 0; j < p; ++j) {
      sc[j] += m->observed[j] - total->mean[j];
      for (size_t k = 0; k <= j; ++k) in[j * p + k] += total->covariance[j * p + k];
    }
  }
  *value = total_value;
  *score = sc;
  *score_size = p;
  *info = datamunge_cmat_ld_of(in, p, p);
  return DATAMUNGE_OK;
}

static datamunge_status model_accept(void* user) {
  Model* m = (Model*)user;
  long double* t = m->score[0];
  m->score[0] = m->score[1];
  m->score[1] = t;
  t = m->info[0];
  m->info[0] = m->info[1];
  m->info[1] = t;
  return DATAMUNGE_OK;
}

/** @brief Ordering of cases and controls along a candidate Newton step. */
static datamunge_status model_step_effect(void* user, const long double* step, size_t n, long double* maximum_out,
                                          int* separates) {
  Model* m = (Model*)user;
  const size_t p = m->p;
  (void)n;
  long double maximum = 0, min_margin = (long double)INFINITY, max_margin = 0;
  for (size_t g = 0; g < m->ngroups; ++g) {
    const Stratum* group = &m->groups[g];
    long double* shift = m->eta;
    DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(group->x, group->size, p),
                                                   datamunge_cvec_ld_of(step, p),
                                                   datamunge_vec_ld_of(shift, group->size)));
    long double case_min = -ZERO_MASS, case_max = ZERO_MASS, control_min = -ZERO_MASS, control_max = ZERO_MASS;
    for (size_t i = 0; i < group->size; ++i) {
      maximum = ld_max(maximum, fabsl(shift[i]));
      if (group->selected[i]) {
        case_min = ld_min(case_min, shift[i]);
        case_max = ld_max(case_max, shift[i]);
      } else {
        control_min = ld_min(control_min, shift[i]);
        control_max = ld_max(control_max, shift[i]);
      }
    }
    min_margin = ld_min(min_margin, case_min - control_max);
    max_margin = ld_max(max_margin, case_max - control_min);
  }
  const long double rounding = 64 * LDBL_EPSILON * maximum;
  *maximum_out = maximum;
  *separates = min_margin >= -rounding && max_margin > rounding;
  return DATAMUNGE_OK;
}

/** @brief Forward-backward log recursion for inclusion probabilities at a fixed case total. */
static datamunge_status assign_probabilities(const Stratum* group, size_t p, const long double* beta, double* result) {
  const size_t n = group->size, m = group->count;
  if (n == SIZE_MAX || n + 1 > SIZE_MAX / (m + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "conditional_logistic: probability table exceeds capacity");
  long double* eta = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* forward = (long double*)datamunge_alloc((n + 1) * (m + 1) * sizeof(long double));
  long double* suffix = (long double*)datamunge_alloc(m * sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!eta || !forward || !suffix) {
    st = no_memory();
    goto done;
  }
  if ((st = logits(group, p, beta, eta)) != DATAMUNGE_OK) goto done;
  const size_t w = m + 1;
  for (size_t k = 0; k < (n + 1) * w; ++k) forward[k] = ZERO_MASS;
  forward[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    forward[(i + 1) * w] = 0;
    const size_t top = i + 1 < m ? i + 1 : m;
    for (size_t k = 1; k <= top; ++k)
      forward[(i + 1) * w + k] = log_add(forward[i * w + k], forward[i * w + k - 1] + eta[i]);
  }
  for (size_t k = 0; k < m; ++k) suffix[k] = ZERO_MASS;
  suffix[0] = 0;
  for (size_t i = n; i-- > 0;) {
    long double numerator = ZERO_MASS;
    for (size_t k = 0; k < m; ++k) numerator = log_add(numerator, forward[i * w + k] + suffix[m - 1 - k]);
    const long double lp = eta[i] + numerator - forward[n * w + m];
    const long double log_probability = lp < 0.0L ? lp : 0.0L;
    result[group->rows[i]] = (double)(group->complement ? -expm1l(log_probability) : expl(log_probability));
    const size_t top = n - i < m - 1 ? n - i : m - 1;
    for (size_t k = top; k > 0; --k) suffix[k] = log_add(suffix[k], suffix[k - 1] + eta[i]);
  }
done:
  datamunge_free(eta);
  datamunge_free(forward);
  datamunge_free(suffix);
  return st;
}

datamunge_stats_ConditionalLogisticOptions datamunge_stats_ConditionalLogisticOptions_default(void) {
  datamunge_stats_ConditionalLogisticOptions o;
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  return o;
}

void datamunge_stats_ConditionalLogisticResult_clear(datamunge_stats_ConditionalLogisticResult* result) {
  if (!result) return;
  datamunge_free(result->coefficients);
  datamunge_free(result->covariance);
  datamunge_free(result->fitted_probabilities);
  memset(result, 0, sizeof *result);
}

/** @brief Stable merge sort of row indices by stratum label. */
static void sort_rows(size_t* idx, size_t* tmp, size_t n, const int64_t* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_conditional_logistic(datamunge_cmat_f64 predictors, const double* cases,
                                                      size_t n_cases, const int64_t* strata, size_t n_strata,
                                                      const datamunge_stats_ConditionalLogisticOptions* options,
                                                      datamunge_stats_ConditionalLogisticResult* out) {
  const datamunge_stats_ConditionalLogisticOptions opt =
      options ? *options : datamunge_stats_ConditionalLogisticOptions_default();
  const size_t n = predictors.rows, p = predictors.cols;
  int valid = !(p == 0 || n == 0 || n_cases != n || n_strata != n || opt.max_iterations == 0 ||
                !(opt.tolerance > 0 && opt.tolerance < 1));
  for (size_t i = 0; i < n && valid; ++i)
    for (size_t j = 0; j < p && valid; ++j) valid = isfinite(AT(predictors, i, j));
  for (size_t i = 0; i < n && valid; ++i) valid = cases[i] == 0 || cases[i] == 1;
  if (!valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conditional_logistic: invalid design, cases, strata, or controls");

  datamunge_status st = DATAMUNGE_OK;
  size_t *idx = NULL, *tmp = NULL;
  Stratum* groups = NULL;
  size_t ngroups = 0;
  long double *scales = NULL, *beta = NULL, *inverse = NULL, *identity = NULL;
  Model model;
  memset(&model, 0, sizeof model);
  datamunge_stats_NewtonFit fit;
  memset(&fit, 0, sizeof fit);
  datamunge_stats_ConditionalLogisticResult result;
  memset(&result, 0, sizeof result);

  idx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  groups = (Stratum*)datamunge_calloc(n, sizeof(Stratum));
  scales = (long double*)datamunge_calloc(p, sizeof(long double));
  if (!idx || !tmp || !groups || !scales) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  sort_rows(idx, tmp, n, strata);
  for (size_t start = 0; start < n;) {
    size_t end = start + 1;
    while (end < n && strata[idx[end]] == strata[idx[start]]) ++end;
    const size_t size = end - start;
    size_t count = 0;
    for (size_t i = start; i < end; ++i) count += cases[idx[i]] == 1;
    if (count != 0 && count != size) {
      Stratum* group = &groups[ngroups++];
      const bool complement = size - count < count;
      group->size = size;
      group->count = count < size - count ? count : size - count;
      group->complement = complement;
      group->x = (long double*)datamunge_alloc(size * p * sizeof(long double));
      group->rows = (size_t*)datamunge_alloc(size * sizeof(size_t));
      group->selected = (bool*)datamunge_alloc(size * sizeof(bool));
      if (!group->x || !group->rows || !group->selected) {
        st = no_memory();
        goto done;
      }
      memcpy(group->rows, idx + start, size * sizeof(size_t));
      for (size_t i = 0; i < size; ++i) {
        group->selected[i] = (cases[group->rows[i]] == 1) != complement;
        for (size_t j = 0; j < p; ++j) {
          const long double difference =
              (long double)AT(predictors, group->rows[i], j) - AT(predictors, group->rows[0], j);
          group->x[i * p + j] = complement ? -difference : difference;
          scales[j] = ld_max(scales[j], fabsl(difference));
        }
      }
      if (size > model.max_size) model.max_size = size;
      if (group->count > model.max_count) model.max_count = group->count;
    }
    start = end;
  }
  {
    int ok = ngroups > 0;
    for (size_t j = 0; j < p && ok; ++j) ok = scales[j] > 0 && isfinite(scales[j]);
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "conditional_logistic: no mixed strata or a constant within-stratum predictor");
      goto done;
    }
  }
  for (size_t g = 0; g < ngroups; ++g)
    for (size_t i = 0; i < groups[g].size; ++i)
      for (size_t j = 0; j < p; ++j) groups[g].x[i * p + j] /= scales[j];

  model.groups = groups;
  model.ngroups = ngroups;
  model.p = p;
  model.eta = (long double*)datamunge_alloc(model.max_size * sizeof(long double));
  model.delta = (long double*)datamunge_alloc(p * sizeof(long double));
  model.observed = (long double*)datamunge_alloc(p * sizeof(long double));
  model.sums = (Moments*)datamunge_calloc(model.max_count + 1, sizeof(Moments));
  for (int s = 0; s < 2; ++s) {
    model.score[s] = (long double*)datamunge_alloc(p * sizeof(long double));
    model.info[s] = (long double*)datamunge_alloc(p * p * sizeof(long double));
  }
  beta = (long double*)datamunge_calloc(p, sizeof(long double));
  if (!model.eta || !model.delta || !model.observed || !model.sums || !model.score[0] || !model.score[1] ||
      !model.info[0] || !model.info[1] || !beta) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k <= model.max_count; ++k) {
    model.sums[k].mean = (long double*)datamunge_alloc(p * sizeof(long double));
    model.sums[k].covariance = (long double*)datamunge_alloc(p * p * sizeof(long double));
    if (!model.sums[k].mean || !model.sums[k].covariance) {
      st = no_memory();
      goto done;
    }
  }
  {
    const datamunge_stats_NewtonObjective objective = {model_evaluate, model_accept, model_step_effect, &model};
    if ((st = datamunge_stats_maximize_likelihood_newton(beta, p, opt.max_iterations, opt.tolerance, 1, &objective,
                                                         &fit)) != DATAMUNGE_OK)
      goto done;
  }
  if (!fit.found) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conditional_logistic: predictor design is aliased within strata");
    goto done;
  }
  switch (fit.status) {
    case DATAMUNGE_STATS_NEWTON_CONVERGED: result.status = DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_CONVERGED; break;
    case DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT: result.status = DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_ITERATION_LIMIT; break;
    case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE:
      result.status = DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_NUMERICAL_FAILURE;
      break;
    case DATAMUNGE_STATS_NEWTON_SEPARATED: result.status = DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_SEPARATED; break;
  }
  result.p = p;
  result.n = n;
  result.informative_strata = ngroups;
  result.iterations = fit.iterations;
  if ((st = output(fit.value, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
  if ((st = output(fit.null_value, &result.null_log_likelihood)) != DATAMUNGE_OK) goto done;
  result.coefficients = (double*)datamunge_alloc(p * sizeof(double));
  result.fitted_probabilities = (double*)datamunge_alloc(n * sizeof(double));
  if (!result.coefficients || !result.fitted_probabilities) {
    st = no_memory();
    goto done;
  }
  memcpy(result.fitted_probabilities, cases, n * sizeof(double));
  for (size_t j = 0; j < p; ++j)
    if ((st = output(beta[j] / scales[j], &result.coefficients[j])) != DATAMUNGE_OK) goto done;
  if (result.status == DATAMUNGE_STATS_CONDITIONAL_LOGISTIC_CONVERGED) {
    inverse = (long double*)datamunge_alloc(p * p * sizeof(long double));
    identity = (long double*)datamunge_alloc(p * p * sizeof(long double));
    result.covariance = (double*)datamunge_alloc(p * p * sizeof(double));
    if (!inverse || !identity || !result.covariance) {
      st = no_memory();
      goto done;
    }
    if ((st = datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(identity, p, p))) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
             datamunge_cmat_ld_of(fit.factor, fit.factor_size, fit.factor_size), fit.factor_ok,
             datamunge_cmat_ld_of(identity, p, p), datamunge_mat_ld_of(inverse, fit.factor_size, p))) != DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) {
        double v = 0;
        if ((st = output(inverse[j * p + k] / scales[j] / scales[k], &v)) != DATAMUNGE_OK) goto done;
        result.covariance[j * p + k] = result.covariance[k * p + j] = v;
      }
  }
  for (size_t g = 0; g < ngroups; ++g)
    if ((st = assign_probabilities(&groups[g], p, beta, result.fitted_probabilities)) != DATAMUNGE_OK) goto done;
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_ConditionalLogisticResult_clear(&result);
  datamunge_stats_NewtonFit_clear(&fit);
  if (groups)
    for (size_t g = 0; g < ngroups; ++g) {
      datamunge_free(groups[g].x);
      datamunge_free(groups[g].rows);
      datamunge_free(groups[g].selected);
    }
  if (model.sums)
    for (size_t k = 0; k <= model.max_count; ++k) {
      datamunge_free(model.sums[k].mean);
      datamunge_free(model.sums[k].covariance);
    }
  datamunge_free(model.sums);
  datamunge_free(model.eta);
  datamunge_free(model.delta);
  datamunge_free(model.observed);
  for (int s = 0; s < 2; ++s) {
    datamunge_free(model.score[s]);
    datamunge_free(model.info[s]);
  }
  datamunge_free(groups);
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(scales);
  datamunge_free(beta);
  datamunge_free(inverse);
  datamunge_free(identity);
  return st;
}
