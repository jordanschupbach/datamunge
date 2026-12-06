/** @file ordinal_regression.c
 *  @brief Cumulative-logit likelihood in centred unit-range predictor coordinates, maximized with
 *         the safeguarded Newton solver, and the efficient score test of parallel slopes.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/ordinal_regression.h>

#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "ordinal_regression: out of memory");
}

static long double ld_max(long double a, long double b) { return a < b ? b : a; }

/** @brief Ordinal data in centred unit-range predictor coordinates. */
typedef struct Problem {
  const long double* x; /**< n x p */
  const size_t* y;      /**< zero-based outcomes */
  const long double* weights;
  size_t n, p, thresholds;
  long double* score[2];
  long double* info[2];
} Problem;

/** @brief Contribution of one category and its two incident thresholds. */
typedef struct Category {
  long double log_probability, lower_base, upper_base, lower_variance, upper_variance, gap_score;
} Category;

static long double sigmoid(long double x) {
  const long double e = expl(-fabsl(x));
  return x >= 0 ? 1 / (1 + e) : e / (1 + e);
}

static long double log_sigmoid(long double x) { return (0.0L < x ? 0.0L : x) - log1pl(expl(-fabsl(x))); }

/** @brief One category without subtracting nearly equal cumulative probabilities. */
static Category category(const long double* cutpoints, size_t t, long double offset, size_t y) {
  Category r;
  memset(&r, 0, sizeof r);
  if (y > 0) {
    const long double a = cutpoints[y - 1] - offset;
    r.log_probability += log_sigmoid(-a);
    r.lower_base = -sigmoid(a);
    r.lower_variance = -r.lower_base * sigmoid(-a);
  }
  if (y < t) {
    const long double b = cutpoints[y] - offset;
    r.log_probability += log_sigmoid(b);
    r.upper_base = sigmoid(-b);
    r.upper_variance = r.upper_base * sigmoid(b);
  }
  if (y > 0 && y < t) {
    const long double gap = cutpoints[y] - cutpoints[y - 1];
    const long double difference = -expm1l(-gap);
    r.log_probability += logl(difference);
    r.gap_score = expl(-gap) / difference;
  }
  return r;
}

/** @brief Strict increase (no adjacent pair with c[i] >= c[i + 1]). */
static int ordered(const long double* c, size_t t) {
  for (size_t i = 0; i + 1 < t; ++i)
    if (c[i] >= c[i + 1]) return 0;
  return 1;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ordinal_regression: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static long double linear_predictor(const Problem* pr, size_t row, const long double* beta) {
  long double value = 0;
  for (size_t j = 0; j < pr->p; ++j) value = fmal(pr->x[row * pr->p + j], beta[pr->thresholds + j], value);
  return value;
}

static datamunge_status model_evaluate(void* user, const long double* beta, size_t d, int slot, long double* value,
                                       const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Problem* pr = (Problem*)user;
  const size_t t = pr->thresholds, p = pr->p;
  long double* sc = pr->score[slot];
  long double* in = pr->info[slot];
  if (!ordered(beta, t)) {
    *value = -(long double)INFINITY;
    *score = sc;
    *score_size = 0;
    *info = datamunge_cmat_ld_of(in, 0, 0);
    return DATAMUNGE_OK;
  }
  memset(sc, 0, d * sizeof(long double));
  memset(in, 0, d * d * sizeof(long double));
#define INFO(i, j) in[(i) * d + (j)]
  long double total = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    const size_t y = pr->y[i];
    const long double w = pr->weights[i];
    const Category term = category(beta, t, linear_predictor(pr, i, beta), y);
    total += w * term.log_probability;
    if (y > 0) {
      sc[y - 1] += w * (term.lower_base - term.gap_score);
      INFO(y - 1, y - 1) += w * term.lower_variance;
    }
    if (y < t) {
      sc[y] += w * (term.upper_base + term.gap_score);
      INFO(y, y) += w * term.upper_variance;
    }
    if (y > 0 && y < t) {
      const long double gap_information = w * term.gap_score * (1 + term.gap_score);
      INFO(y - 1, y - 1) += gap_information;
      INFO(y, y) += gap_information;
      INFO(y, y - 1) -= gap_information;
    }
    const long double combined_variance = w * (term.lower_variance + term.upper_variance);
    for (size_t j = 0; j < p; ++j) {
      const long double x = pr->x[i * p + j];
      sc[t + j] -= w * x * (term.lower_base + term.upper_base);
      if (y > 0) INFO(t + j, y - 1) -= w * x * term.lower_variance;
      if (y < t) INFO(t + j, y) -= w * x * term.upper_variance;
      for (size_t k = 0; k <= j; ++k) INFO(t + j, t + k) += combined_variance * x * pr->x[i * p + k];
    }
  }
#undef INFO
  *value = total;
  *score = sc;
  *score_size = d;
  *info = datamunge_cmat_ld_of(in, d, d);
  return DATAMUNGE_OK;
}

static datamunge_status model_accept(void* user) {
  Problem* pr = (Problem*)user;
  long double* tmp = pr->score[0];
  pr->score[0] = pr->score[1];
  pr->score[1] = tmp;
  tmp = pr->info[0];
  pr->info[0] = pr->info[1];
  pr->info[1] = tmp;
  return DATAMUNGE_OK;
}

static datamunge_status model_step_effect(void* user, const long double* step, size_t dim, long double* maximum_out,
                                          int* separates) {
  const Problem* pr = (const Problem*)user;
  (void)dim;
  const size_t t = pr->thresholds;
  long double maximum = 0, violation = 0, improvement = 0;
  for (size_t j = 1; j < t; ++j) violation = ld_max(violation, step[j - 1] - step[j]);
  for (size_t i = 0; i < pr->n; ++i) {
    const long double shift = linear_predictor(pr, i, step);
    const size_t y = pr->y[i];
    for (size_t j = 0; j < t; ++j) maximum = ld_max(maximum, fabsl(step[j] - shift));
    if (y > 0) {
      violation = ld_max(violation, step[y - 1] - shift);
      improvement = ld_max(improvement, shift - step[y - 1]);
    }
    if (y < t) {
      violation = ld_max(violation, shift - step[y]);
      improvement = ld_max(improvement, step[y] - shift);
    }
  }
  const long double rounding = 64 * LDBL_EPSILON * maximum;
  *maximum_out = maximum;
  *separates = violation <= rounding && improvement > rounding;
  return DATAMUNGE_OK;
}

static datamunge_status check_square(size_t dimension) {
  if (dimension > SIZE_MAX / dimension)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordinal_regression: information dimensions exceed capacity");
  return DATAMUNGE_OK;
}

/** @brief Maps a full coefficient index to the common-slope coefficient. */
static size_t restricted_index(size_t j, size_t width, size_t t) { return j % width == 0 ? j / width : t + j % width - 1; }

/** @brief Efficient Rao statistic with expected information for the full model; *found is 0 when
 *         inapplicable or inestimable. */
static datamunge_status test_parallel(const Problem* pr, const long double* beta, int* found,
                                      datamunge_stats_ParallelSlopesTest* out) {
  const size_t t = pr->thresholds, p = pr->p, width = p + 1;
  *found = 0;
  if (p == 0 || t < 2) return DATAMUNGE_OK;
  if (t > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordinal_regression: score test dimensions exceed capacity");
  const size_t full = t * width;
  DATAMUNGE_TRY(check_square(full));
  const size_t r = t + p;
  datamunge_status st = DATAMUNGE_OK;
  long double* info = (long double*)datamunge_calloc(full * full, sizeof(long double));
  long double* score = (long double*)datamunge_calloc(full, sizeof(long double));
  long double* row = (long double*)datamunge_calloc(width, sizeof(long double));
  long double* L = (long double*)datamunge_calloc(full * full, sizeof(long double));
  long double* reduced = (long double*)datamunge_calloc(r * r, sizeof(long double));
  long double* reduced_score = (long double*)datamunge_calloc(r, sizeof(long double));
  long double* RL = (long double*)datamunge_calloc(r * r, sizeof(long double));
  long double* full_solve = (long double*)datamunge_calloc(full, sizeof(long double));
  long double* reduced_solve = (long double*)datamunge_calloc(r, sizeof(long double));
  if (!info || !score || !row || !L || !reduced || !reduced_score || !RL || !full_solve || !reduced_solve) {
    st = no_memory();
    goto done;
  }
  row[0] = 1;
#define INFO(i, j) info[(i) * full + (j)]
  for (size_t i = 0; i < pr->n; ++i) {
    const long double eta = linear_predictor(pr, i, beta);
    const long double w = pr->weights[i];
    for (size_t j = 0; j < p; ++j) row[j + 1] = -pr->x[i * p + j];
    for (size_t y = 0; y <= t; ++y) {
      const Category term = category(beta, t, eta, y);
      const long double lower = term.lower_base - term.gap_score;
      const long double upper = term.upper_base + term.gap_score;
      const long double probability = w * expl(term.log_probability);
      for (size_t j = 0; j < width; ++j) {
        if (y == pr->y[i]) {
          if (y > 0) score[(y - 1) * width + j] += w * lower * row[j];
          if (y < t) score[y * width + j] += w * upper * row[j];
        }
        for (size_t k = 0; k <= j; ++k) {
          if (y > 0) INFO((y - 1) * width + j, (y - 1) * width + k) += probability * lower * lower * row[j] * row[k];
          if (y < t) INFO(y * width + j, y * width + k) += probability * upper * upper * row[j] * row[k];
        }
        if (y > 0 && y < t)
          for (size_t k = 0; k < width; ++k)
            INFO(y * width + j, (y - 1) * width + k) += probability * upper * lower * row[j] * row[k];
      }
    }
  }
  int full_ok = 0, reduced_ok = 0;
  if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(info, full, full), datamunge_mat_ld_of(L, full, full),
                                         &full_ok)) != DATAMUNGE_OK)
    goto done;
  if (!full_ok) goto done;
  for (size_t j = 0; j < full; ++j) {
    const size_t a = restricted_index(j, width, t);
    reduced_score[a] += score[j];
    for (size_t k = 0; k <= j; ++k) {
      const size_t b = restricted_index(k, width, t);
      const size_t hi = a < b ? b : a, lo = b < a ? b : a;
      reduced[hi * r + lo] += (j != k && a == b ? 2 : 1) * INFO(j, k);
    }
  }
#undef INFO
  if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(reduced, r, r), datamunge_mat_ld_of(RL, r, r),
                                         &reduced_ok)) != DATAMUNGE_OK)
    goto done;
  if (!reduced_ok) goto done;
  if ((st = datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(L, full, full), full_ok,
                                                            datamunge_cvec_ld_of(score, full),
                                                            datamunge_vec_ld_of(full_solve, full))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(RL, r, r), reduced_ok,
                                                            datamunge_cvec_ld_of(reduced_score, r),
                                                            datamunge_vec_ld_of(reduced_solve, r))) != DATAMUNGE_OK)
    goto done;
  {
    long double full_stat = 0.0L, reduced_stat = 0.0L;
    for (size_t j = 0; j < full; ++j) full_stat = full_stat + score[j] * full_solve[j];
    for (size_t j = 0; j < r; ++j) reduced_stat = reduced_stat + reduced_score[j] * reduced_solve[j];
    const long double delta = full_stat - reduced_stat;
    if (!isfinite(delta) || delta < -1e-10L * (1 + fabsl(full_stat))) goto done;
    double statistic = 0, pv = 0;
    if ((st = output(0.0L < delta ? delta : 0.0L, &statistic)) != DATAMUNGE_OK) goto done;
    const size_t df = p * (t - 1);
    if ((st = datamunge_random_gamma_cdf(statistic, (double)df / 2, 2, 0, &pv)) != DATAMUNGE_OK) goto done;
    out->statistic = statistic;
    out->degrees_of_freedom = df;
    out->p_value = pv;
    *found = 1;
  }
done:
  datamunge_free(info);
  datamunge_free(score);
  datamunge_free(row);
  datamunge_free(L);
  datamunge_free(reduced);
  datamunge_free(reduced_score);
  datamunge_free(RL);
  datamunge_free(full_solve);
  datamunge_free(reduced_solve);
  return st;
}

datamunge_stats_OrdinalRegressionOptions datamunge_stats_OrdinalRegressionOptions_default(void) {
  datamunge_stats_OrdinalRegressionOptions o;
  memset(&o, 0, sizeof o);
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  o.test_parallel_slopes = 1;
  return o;
}

void datamunge_stats_OrdinalRegressionResult_clear(datamunge_stats_OrdinalRegressionResult* result) {
  if (!result) return;
  datamunge_free(result->levels);
  datamunge_free(result->cutpoints);
  datamunge_free(result->coefficients);
  datamunge_free(result->covariance);
  datamunge_free(result->fitted_probabilities);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_ordinal_regression_predict(const double* cutpoints, size_t n_cutpoints,
                                                            size_t level_count, const double* coefficients,
                                                            size_t n_coefficients, datamunge_cmat_f64 design,
                                                            double* out) {
  long double* cuts = (long double*)datamunge_alloc((n_cutpoints ? n_cutpoints : 1) * sizeof(long double));
  if (!cuts) return no_memory();
  for (size_t j = 0; j < n_cutpoints; ++j) cuts[j] = cutpoints[j];
  int ok = !(n_cutpoints == 0 || n_cutpoints + 1 != level_count || design.cols != n_coefficients);
  for (size_t j = 0; j < n_cutpoints && ok; ++j) ok = isfinite(cutpoints[j]);
  if (ok) ok = ordered(cuts, n_cutpoints);
  for (size_t j = 0; j < n_coefficients && ok; ++j) ok = isfinite(coefficients[j]);
  for (size_t i = 0; i < design.rows && ok; ++i)
    for (size_t j = 0; j < design.cols && ok; ++j) ok = isfinite(AT(design, i, j));
  datamunge_status st = DATAMUNGE_OK;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordinal_regression: invalid prediction design or fitted parameters");
    goto done;
  }
  for (size_t i = 0; i < design.rows; ++i) {
    long double eta = 0;
    for (size_t j = 0; j < design.cols; ++j) {
      /* Materialize both conversions before TinyCC passes long double arguments. */
      const long double predictor = AT(design, i, j), coefficient = coefficients[j];
      eta = fmal(predictor, coefficient, eta);
    }
    if (!isfinite(eta)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "ordinal_regression: nonfinite query predictor");
      goto done;
    }
    for (size_t y = 0; y < level_count; ++y)
      if ((st = output(expl(category(cuts, n_cutpoints, eta, y).log_probability), &out[i * level_count + y])) !=
          DATAMUNGE_OK)
        goto done;
  }
done:
  datamunge_free(cuts);
  return st;
}

static int compare_i64(const void* a, const void* b) {
  const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_ordinal_regression(datamunge_cmat_f64 design, const int64_t* labels, size_t n_labels,
                                                    const datamunge_stats_OrdinalRegressionOptions* options,
                                                    datamunge_stats_OrdinalRegressionResult* out) {
  const datamunge_stats_OrdinalRegressionOptions opt =
      options ? *options : datamunge_stats_OrdinalRegressionOptions_default();
  const size_t n = design.rows, p = design.cols;
  int valid = !(n < 2 || p >= n || n_labels != n || (opt.weights_size != 0 && opt.weights_size != n) ||
                opt.max_iterations == 0 || !(opt.tolerance > 0 && opt.tolerance < 1));
  for (size_t i = 0; i < n && valid; ++i)
    for (size_t j = 0; j < p && valid; ++j) valid = isfinite(AT(design, i, j));
  for (size_t i = 0; i < opt.weights_size && valid; ++i) valid = opt.weights[i] > 0 && isfinite(opt.weights[i]);
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordinal_regression: invalid input dimensions or controls");

  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_OrdinalRegressionResult result;
  memset(&result, 0, sizeof result);
  datamunge_stats_NewtonFit fit;
  memset(&fit, 0, sizeof fit);
  Problem pr;
  memset(&pr, 0, sizeof pr);
  long double *x = NULL, *weights = NULL, *center = NULL, *scales = NULL, *totals = NULL, *beta = NULL, *right = NULL,
              *jac = NULL, *ident = NULL, *inv = NULL, *tmp = NULL, *jact = NULL, *cov = NULL;
  size_t* y = NULL;

  int64_t* levels = (int64_t*)datamunge_alloc(n * sizeof(int64_t));
  if (!levels) return no_memory();
  memcpy(levels, labels, n * sizeof(int64_t));
  qsort(levels, n, sizeof(int64_t), compare_i64);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (k == 0 || levels[k - 1] != levels[i]) levels[k++] = levels[i];
  result.levels = levels;
  result.level_count = k;
  if (k < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordinal_regression: at least two levels are required");
    goto done;
  }
  const size_t t = k - 1;
  if (p > SIZE_MAX - t) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordinal_regression: parameter count exceeds capacity");
    goto done;
  }
  if ((st = check_square(p + t)) != DATAMUNGE_OK) goto done;
  const size_t d = p + t;
  x = (long double*)datamunge_calloc(n * p + 1, sizeof(long double));
  weights = (long double*)datamunge_alloc(n * sizeof(long double));
  y = (size_t*)datamunge_alloc(n * sizeof(size_t));
  center = (long double*)datamunge_calloc(p + 1, sizeof(long double));
  scales = (long double*)datamunge_calloc(p + 1, sizeof(long double));
  totals = (long double*)datamunge_calloc(t + 1, sizeof(long double));
  beta = (long double*)datamunge_calloc(d, sizeof(long double));
  right = (long double*)datamunge_calloc(t, sizeof(long double));
  if (!x || !weights || !y || !center || !scales || !totals || !beta || !right) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    center[j] = AT(design, 0, j);
    for (size_t i = 0; i < n; ++i) {
      x[i * p + j] = (long double)AT(design, i, j) - center[j];
      scales[j] = ld_max(scales[j], fabsl(x[i * p + j]));
    }
    if (!(scales[j] > 0) || !isfinite(scales[j])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordinal_regression: predictor must vary and have finite range");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * p + j] /= scales[j];
  }
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = k;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (levels[mid] < labels[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    y[i] = lo;
    weights[i] = opt.weights_size != 0 ? (long double)opt.weights[i] : 1;
    totals[y[i]] += weights[i];
  }
  {
    long double tail = 0, head = 0;
    for (size_t j = t; j-- > 0;) right[j] = tail += totals[j + 1];
    for (size_t j = 0; j < t; ++j) {
      head += totals[j];
      beta[j] = logl(head) - logl(right[j]);
    }
  }
  if (!ordered(beta, t)) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "ordinal_regression: marginal category spacings exceed working precision");
    goto done;
  }
  pr.x = x, pr.y = y, pr.weights = weights, pr.n = n, pr.p = p, pr.thresholds = t;
  for (int s = 0; s < 2; ++s) {
    pr.score[s] = (long double*)datamunge_alloc(d * sizeof(long double));
    pr.info[s] = (long double*)datamunge_alloc(d * d * sizeof(long double));
    if (!pr.score[s] || !pr.info[s]) {
      st = no_memory();
      goto done;
    }
  }
  {
    const datamunge_stats_NewtonObjective objective = {model_evaluate, model_accept, model_step_effect, &pr};
    if ((st = datamunge_stats_maximize_likelihood_newton(beta, d, opt.max_iterations, opt.tolerance, 1, &objective,
                                                         &fit)) != DATAMUNGE_OK)
      goto done;
  }
  if (!fit.found) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "ordinal_regression: design is aliased or initial information is singular");
    goto done;
  }
  switch (fit.status) {
    case DATAMUNGE_STATS_NEWTON_CONVERGED: result.status = DATAMUNGE_STATS_ORDINAL_REGRESSION_CONVERGED; break;
    case DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT: result.status = DATAMUNGE_STATS_ORDINAL_REGRESSION_ITERATION_LIMIT; break;
    case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE:
      result.status = DATAMUNGE_STATS_ORDINAL_REGRESSION_NUMERICAL_FAILURE;
      break;
    case DATAMUNGE_STATS_NEWTON_SEPARATED: result.status = DATAMUNGE_STATS_ORDINAL_REGRESSION_SEPARATED; break;
  }
  result.p = p;
  result.n = n;
  result.iterations = fit.iterations;
  if ((st = output(fit.value, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
  result.coefficients = (double*)datamunge_alloc((p ? p : 1) * sizeof(double));
  result.cutpoints = (double*)datamunge_alloc(t * sizeof(double));
  if (!result.coefficients || !result.cutpoints) {
    st = no_memory();
    goto done;
  }
  {
    long double shift = 0;
    for (size_t j = 0; j < p; ++j) {
      const long double coefficient = beta[t + j] / scales[j];
      if ((st = output(coefficient, &result.coefficients[j])) != DATAMUNGE_OK) goto done;
      shift = fmal(center[j], coefficient, shift);
    }
    for (size_t j = 0; j < t; ++j)
      if ((st = output(beta[j] + shift, &result.cutpoints[j])) != DATAMUNGE_OK) goto done;
  }
  for (size_t j = 0; j + 1 < t; ++j)
    if (result.cutpoints[j] >= result.cutpoints[j + 1]) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "ordinal_regression: fitted thresholds lose order in double precision");
      goto done;
    }
  if (result.status == DATAMUNGE_STATS_ORDINAL_REGRESSION_CONVERGED) {
    jac = (long double*)datamunge_alloc(d * d * sizeof(long double));
    ident = (long double*)datamunge_alloc(d * d * sizeof(long double));
    inv = (long double*)datamunge_alloc(d * d * sizeof(long double));
    tmp = (long double*)datamunge_alloc(d * d * sizeof(long double));
    jact = (long double*)datamunge_alloc(d * d * sizeof(long double));
    cov = (long double*)datamunge_alloc(d * d * sizeof(long double));
    result.covariance = (double*)datamunge_alloc(d * d * sizeof(double));
    if (!jac || !ident || !inv || !tmp || !jact || !cov || !result.covariance) {
      st = no_memory();
      goto done;
    }
    datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(jac, d, d));
    datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(ident, d, d));
    for (size_t j = 0; j < p; ++j) {
      jac[(t + j) * d + t + j] = 1 / scales[j];
      for (size_t c = 0; c < t; ++c) jac[c * d + t + j] = center[j] / scales[j];
    }
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
             datamunge_cmat_ld_of(fit.factor, fit.factor_size, fit.factor_size), fit.factor_ok,
             datamunge_cmat_ld_of(ident, d, d), datamunge_mat_ld_of(inv, fit.factor_size, d))) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(jac, d, d), datamunge_cmat_ld_of(inv, d, d),
                                               datamunge_mat_ld_of(tmp, d, d))) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_transpose_ld(datamunge_cmat_ld_of(jac, d, d), datamunge_mat_ld_of(jact, d, d))) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(tmp, d, d), datamunge_cmat_ld_of(jact, d, d),
                                               datamunge_mat_ld_of(cov, d, d))) != DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; j < d; ++j)
      for (size_t c = 0; c <= j; ++c) {
        double v = 0;
        if ((st = output(cov[j * d + c], &v)) != DATAMUNGE_OK) goto done;
        result.covariance[j * d + c] = result.covariance[c * d + j] = v;
      }
    if (opt.test_parallel_slopes)
      if ((st = test_parallel(&pr, beta, &result.has_parallel_slopes, &result.parallel_slopes)) != DATAMUNGE_OK)
        goto done;
  }
  result.fitted_probabilities = (double*)datamunge_alloc(n * k * sizeof(double));
  if (!result.fitted_probabilities) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_stats_ordinal_regression_predict(result.cutpoints, t, k, result.coefficients, p, design,
                                                       result.fitted_probabilities)) != DATAMUNGE_OK)
    goto done;
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_OrdinalRegressionResult_clear(&result);
  datamunge_stats_NewtonFit_clear(&fit);
  for (int s = 0; s < 2; ++s) {
    datamunge_free(pr.score[s]);
    datamunge_free(pr.info[s]);
  }
  datamunge_free(x);
  datamunge_free(weights);
  datamunge_free(y);
  datamunge_free(center);
  datamunge_free(scales);
  datamunge_free(totals);
  datamunge_free(beta);
  datamunge_free(right);
  datamunge_free(jac);
  datamunge_free(ident);
  datamunge_free(inv);
  datamunge_free(tmp);
  datamunge_free(jact);
  datamunge_free(cov);
  return st;
}
