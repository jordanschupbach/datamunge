/** @file multinomial_logistic.c
 *  @brief Baseline-category multinomial likelihood with joint information, maximized with the
 *         safeguarded Newton solver.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/multinomial_logistic.h>

#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "multinomial_logistic: out of memory");
}

static long double ld_max(long double a, long double b) { return a < b ? b : a; }

/** @brief Narrows a finite reported quantity. */
static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "multinomial_logistic: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Shifted logits, masses and the sum of the masses other than the largest (first maximum). */
static long double softmax(long double* eta, long double* mass, size_t k, size_t* largest) {
  size_t best = 0;
  for (size_t c = 1; c < k; ++c)
    if (eta[best] < eta[c]) best = c;
  *largest = best;
  const long double shift = eta[best];
  long double rest = 0;
  for (size_t c = 0; c < k; ++c) {
    eta[c] -= shift;
    mass[c] = expl(eta[c]);
    if (c != best) rest += mass[c];
  }
  return rest;
}

/** @brief Shared state of the likelihood callbacks. */
typedef struct Model {
  const long double* x; /**< n x p scaled design */
  datamunge_cmat_f64 counts;
  const long double* totals;
  const long double* weights;
  const size_t* others; /**< k - 1 nonbaseline classes */
  size_t n, p, k, d;
  long double *eta, *mass;
  long double* score[2];
  long double* info[2];
} Model;

/** @brief Logits of one row in class order. */
static void logits(const Model* m, size_t row, const long double* beta) {
  for (size_t c = 0; c < m->k; ++c) m->eta[c] = 0.0L;
  for (size_t a = 0; a + 1 < m->k; ++a) {
    long double value = 0;
    for (size_t j = 0; j < m->p; ++j) value = fmal(m->x[row * m->p + j], beta[a * m->p + j], value);
    m->eta[m->others[a]] = value;
  }
}

static datamunge_status model_evaluate(void* user, const long double* beta, size_t dim, int slot, long double* value,
                                       const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  Model* m = (Model*)user;
  (void)dim;
  const size_t p = m->p, d = m->d;
  long double* sc = m->score[slot];
  long double* in = m->info[slot];
  memset(sc, 0, d * sizeof(long double));
  memset(in, 0, d * d * sizeof(long double));
  long double total_value = 0;
  for (size_t i = 0; i < m->n; ++i) {
    const long double total = m->totals[i];
    if (total == 0) continue;
    logits(m, i, beta);
    size_t largest = 0;
    const long double rest = softmax(m->eta, m->mass, m->k, &largest);
    const long double norm = 1 + rest;
    const long double log_norm = log1pl(rest);
    long double observed = 0, other_count = 0;
    for (size_t c = 0; c < m->k; ++c) {
      const double cnt = AT(m->counts, i, c);
      if (cnt != 0) observed += cnt * m->eta[c];
      if (c != largest) other_count += cnt;
    }
    total_value += m->weights[i] * (observed - total * log_norm);
    const long double* xi = m->x + i * p;
    for (size_t a = 0; a + 1 < m->k; ++a) {
      const size_t c = m->others[a];
      const double cnt = AT(m->counts, i, c);
      const long double prob = m->mass[c] / norm;
      const long double opposite_mass = c == largest ? rest : norm - m->mass[c];
      /* Stage both counts as long double before subtracting; TinyCC can reverse the mixed-type expression. */
      const long double observed_count = c == largest ? cnt * (rest / norm) : cnt;
      const long double expected_count = (c == largest ? other_count : total) * prob;
      const long double residual = observed_count - expected_count;
      for (size_t j = 0; j < p; ++j) sc[a * p + j] += m->weights[i] * residual * xi[j];
      for (size_t b = 0; b <= a; ++b) {
        const long double class_covariance = prob * (a == b ? opposite_mass / norm : -m->mass[m->others[b]] / norm);
        const long double factor = m->weights[i] * total * class_covariance;
        for (size_t j = 0; j < p; ++j)
          for (size_t kk = 0; kk < (a == b ? j + 1 : p); ++kk) in[(a * p + j) * d + b * p + kk] += (factor * xi[j]) * xi[kk];
      }
    }
  }
  *value = total_value;
  *score = sc;
  *score_size = d;
  *info = datamunge_cmat_ld_of(in, d, d);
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

/** @brief Whether a coefficient change supports a likelihood recession. */
static datamunge_status model_step_effect(void* user, const long double* step, size_t dim, long double* maximum_out,
                                          int* separates) {
  Model* m = (Model*)user;
  (void)dim;
  long double maximum = 0, largest_violation = 0, largest_gap = 0;
  for (size_t i = 0; i < m->n; ++i) {
    if (m->totals[i] == 0) continue;
    logits(m, i, step);
    long double lo = m->eta[0], hi = m->eta[0];
    for (size_t c = 1; c < m->k; ++c) {
      if (m->eta[c] < lo) lo = m->eta[c];
      if (!(m->eta[c] < hi)) hi = m->eta[c];
    }
    maximum = ld_max(ld_max(maximum, fabsl(lo)), fabsl(hi));
    for (size_t c = 0; c < m->k; ++c)
      if (AT(m->counts, i, c) > 0) largest_violation = ld_max(largest_violation, hi - m->eta[c]);
    largest_gap = ld_max(largest_gap, hi - lo);
  }
  const long double rounding = 64 * LDBL_EPSILON * maximum;
  *maximum_out = maximum;
  *separates = largest_violation <= rounding && largest_gap > rounding;
  return DATAMUNGE_OK;
}

datamunge_stats_MultinomialLogisticOptions datamunge_stats_MultinomialLogisticOptions_default(void) {
  datamunge_stats_MultinomialLogisticOptions o;
  memset(&o, 0, sizeof o);
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  return o;
}

void datamunge_stats_MultinomialLogisticResult_clear(datamunge_stats_MultinomialLogisticResult* result) {
  if (!result) return;
  datamunge_free(result->classes);
  datamunge_free(result->coefficients);
  datamunge_free(result->covariance);
  datamunge_free(result->fitted_probabilities);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_stats_multinomial_logistic_predict(const int64_t* classes, size_t class_count,
                                                              int64_t baseline, datamunge_cmat_f64 coefficients,
                                                              datamunge_cmat_f64 design, double* out) {
  size_t reference = class_count;
  for (size_t c = 0; c < class_count && reference == class_count; ++c)
    if (classes[c] == baseline) reference = c;
  int ok = !(class_count < 2 || reference == class_count || coefficients.rows != class_count - 1 ||
             coefficients.cols != design.cols);
  for (size_t i = 0; i < coefficients.rows && ok; ++i)
    for (size_t j = 0; j < coefficients.cols && ok; ++j) ok = isfinite(AT(coefficients, i, j));
  for (size_t i = 0; i < design.rows && ok; ++i)
    for (size_t j = 0; j < design.cols && ok; ++j) ok = isfinite(AT(design, i, j));
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multinomial_logistic: incompatible prediction design or coefficient layout");
  long double* eta = (long double*)datamunge_alloc(class_count * sizeof(long double));
  long double* mass = (long double*)datamunge_alloc(class_count * sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!eta || !mass) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < design.rows; ++i) {
    size_t a = 0;
    for (size_t c = 0; c < class_count; ++c) {
      if (c == reference) continue;
      long double value = 0;
      for (size_t j = 0; j < design.cols; ++j) {
        /* Convert before the call so TinyCC passes separate long-double operands. */
        const long double predictor = AT(design, i, j);
        const long double coefficient = AT(coefficients, a, j);
        value = fmal(predictor, coefficient, value);
      }
      if (!isfinite(value)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "multinomial_logistic: query logit exceeds finite working range");
        goto done;
      }
      eta[c] = value;
      ++a;
    }
    eta[reference] = 0;
    size_t largest = 0;
    const long double norm = 1 + softmax(eta, mass, class_count, &largest);
    for (size_t c = 0; c < class_count; ++c) out[i * class_count + c] = (double)(mass[c] / norm);
  }
done:
  datamunge_free(eta);
  datamunge_free(mass);
  return st;
}

/** @brief Fits the count representation and assembles the result; takes ownership of @p classes. */
static datamunge_status fit_multinomial(datamunge_cmat_f64 design, datamunge_cmat_f64 counts, int64_t* classes,
                                        size_t classes_count, const datamunge_stats_MultinomialLogisticOptions* opt,
                                        datamunge_stats_MultinomialLogisticResult* out) {
  const size_t n = design.rows, p = design.cols;
  datamunge_status st = DATAMUNGE_OK;
  long double *totals = NULL, *weights = NULL, *scales = NULL, *x = NULL, *beta = NULL, *inverse = NULL,
              *identity = NULL;
  size_t* others = NULL;
  unsigned char* observed = NULL;
  Model model;
  memset(&model, 0, sizeof model);
  datamunge_stats_NewtonFit fit;
  memset(&fit, 0, sizeof fit);
  datamunge_stats_MultinomialLogisticResult result;
  memset(&result, 0, sizeof result);
  result.classes = classes;
  result.class_count = classes_count;

  int valid = !(p == 0 || n < p || counts.rows != n || classes_count < 2 || counts.cols != classes_count ||
                (opt->weights_size != 0 && opt->weights_size != n) || opt->max_iterations == 0 ||
                !(opt->tolerance > 0 && opt->tolerance < 1));
  for (size_t i = 0; i < n && valid; ++i)
    for (size_t j = 0; j < p && valid; ++j) valid = isfinite(AT(design, i, j));
  if (!valid) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: invalid data shape or fit controls");
    goto done;
  }
  {
    const int64_t baseline_label = opt->has_baseline ? opt->baseline : classes[0];
    size_t at = classes_count;
    for (size_t c = 0; c < classes_count && at == classes_count; ++c)
      if (classes[c] == baseline_label) at = c;
    if (at == classes_count) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: baseline must be an observed class label");
      goto done;
    }
    result.baseline = baseline_label;
    others = (size_t*)datamunge_alloc(classes_count * sizeof(size_t));
    if (!others) {
      st = no_memory();
      goto done;
    }
    for (size_t c = 0, a = 0; c < classes_count; ++c)
      if (c != at) others[a++] = c;
  }
  const size_t nothers = classes_count - 1;
  if (p > SIZE_MAX / nothers || p * nothers > SIZE_MAX / (p * nothers)) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "multinomial_logistic: information matrix dimensions exceed capacity");
    goto done;
  }
  const size_t d = p * nothers;
  totals = (long double*)datamunge_calloc(n, sizeof(long double));
  weights = (long double*)datamunge_alloc(n * sizeof(long double));
  scales = (long double*)datamunge_calloc(p, sizeof(long double));
  observed = (unsigned char*)datamunge_calloc(classes_count, 1);
  if (!totals || !weights || !scales || !observed) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    weights[i] = opt->weights_size != 0 ? (long double)opt->weights[i] : 1;
    if (!(weights[i] > 0) || !isfinite(weights[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: weights must be finite and positive");
      goto done;
    }
    for (size_t c = 0; c < classes_count; ++c) {
      const double count = AT(counts, i, c);
      if (!(count >= 0) || !isfinite(count) || count != floor(count)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: counts must be nonnegative integers");
        goto done;
      }
      observed[c] = observed[c] || count > 0;
      totals[i] += count;
    }
    if (totals[i] > 0)
      for (size_t j = 0; j < p; ++j) scales[j] = ld_max(scales[j], fabsl((long double)AT(design, i, j)));
  }
  {
    int ok = 1;
    for (size_t c = 0; c < classes_count && ok; ++c) ok = observed[c];
    for (size_t j = 0; j < p && ok; ++j) ok = scales[j] != 0.0L;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multinomial_logistic: every class must be observed and design columns must be nonzero");
      goto done;
    }
  }
  x = (long double*)datamunge_calloc(n * p, sizeof(long double));
  beta = (long double*)datamunge_calloc(d, sizeof(long double));
  if (!x || !beta) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    if (totals[i] > 0)
      for (size_t j = 0; j < p; ++j) x[i * p + j] = AT(design, i, j) / scales[j];

  model.x = x;
  model.counts = counts;
  model.totals = totals;
  model.weights = weights;
  model.others = others;
  model.n = n, model.p = p, model.k = classes_count, model.d = d;
  model.eta = (long double*)datamunge_alloc(classes_count * sizeof(long double));
  model.mass = (long double*)datamunge_alloc(classes_count * sizeof(long double));
  for (int s = 0; s < 2; ++s) {
    model.score[s] = (long double*)datamunge_alloc(d * sizeof(long double));
    model.info[s] = (long double*)datamunge_alloc(d * d * sizeof(long double));
  }
  if (!model.eta || !model.mass || !model.score[0] || !model.score[1] || !model.info[0] || !model.info[1]) {
    st = no_memory();
    goto done;
  }
  {
    const datamunge_stats_NewtonObjective objective = {model_evaluate, model_accept, model_step_effect, &model};
    if ((st = datamunge_stats_maximize_likelihood_newton(beta, d, opt->max_iterations, opt->tolerance, 1, &objective,
                                                         &fit)) != DATAMUNGE_OK)
      goto done;
  }
  if (!fit.found) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: design is numerically rank deficient");
    goto done;
  }
  switch (fit.status) {
    case DATAMUNGE_STATS_NEWTON_CONVERGED: result.status = DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_CONVERGED; break;
    case DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT: result.status = DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_ITERATION_LIMIT; break;
    case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE:
      result.status = DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_NUMERICAL_FAILURE;
      break;
    case DATAMUNGE_STATS_NEWTON_SEPARATED: result.status = DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_SEPARATED; break;
  }
  result.p = p;
  result.n = n;
  result.iterations = fit.iterations;
  result.coefficients = (double*)datamunge_alloc(d * sizeof(double));
  if (!result.coefficients) {
    st = no_memory();
    goto done;
  }
  if ((st = output(fit.value, &result.log_likelihood)) != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < nothers; ++a)
    for (size_t j = 0; j < p; ++j)
      if ((st = output(beta[a * p + j] / scales[j], &result.coefficients[a * p + j])) != DATAMUNGE_OK) goto done;
  if (result.status == DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_CONVERGED) {
    inverse = (long double*)datamunge_alloc(d * d * sizeof(long double));
    identity = (long double*)datamunge_alloc(d * d * sizeof(long double));
    result.covariance = (double*)datamunge_alloc(d * d * sizeof(double));
    if (!inverse || !identity || !result.covariance) {
      st = no_memory();
      goto done;
    }
    if ((st = datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(identity, d, d))) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
             datamunge_cmat_ld_of(fit.factor, fit.factor_size, fit.factor_size), fit.factor_ok,
             datamunge_cmat_ld_of(identity, d, d), datamunge_mat_ld_of(inverse, fit.factor_size, d))) != DATAMUNGE_OK)
      goto done;
    for (size_t j = 0; j < d; ++j)
      for (size_t k = 0; k <= j; ++k) {
        double v = 0;
        if ((st = output(inverse[j * d + k] / scales[j % p] / scales[k % p], &v)) != DATAMUNGE_OK) goto done;
        result.covariance[j * d + k] = result.covariance[k * d + j] = v;
      }
  }
  result.fitted_probabilities = (double*)datamunge_alloc(((n * classes_count) != 0 ? n * classes_count : 1) * sizeof(double));
  if (!result.fitted_probabilities) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_stats_multinomial_logistic_predict(classes, classes_count, result.baseline,
                                                         datamunge_cmat_f64_of(result.coefficients, nothers, p), design,
                                                         result.fitted_probabilities)) != DATAMUNGE_OK)
    goto done;
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_MultinomialLogisticResult_clear(&result);
  datamunge_stats_NewtonFit_clear(&fit);
  datamunge_free(model.eta);
  datamunge_free(model.mass);
  for (int s = 0; s < 2; ++s) {
    datamunge_free(model.score[s]);
    datamunge_free(model.info[s]);
  }
  datamunge_free(totals);
  datamunge_free(weights);
  datamunge_free(scales);
  datamunge_free(observed);
  datamunge_free(others);
  datamunge_free(x);
  datamunge_free(beta);
  datamunge_free(inverse);
  datamunge_free(identity);
  return st;
}

static int compare_i64(const void* a, const void* b) {
  const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_multinomial_logistic_labels(datamunge_cmat_f64 design, const int64_t* labels,
                                                             size_t n_labels,
                                                             const datamunge_stats_MultinomialLogisticOptions* options,
                                                             datamunge_stats_MultinomialLogisticResult* out) {
  const datamunge_stats_MultinomialLogisticOptions opt =
      options ? *options : datamunge_stats_MultinomialLogisticOptions_default();
  if (design.rows != n_labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: class labels must match design rows");
  int64_t* classes = (int64_t*)datamunge_alloc((n_labels ? n_labels : 1) * sizeof(int64_t));
  if (!classes) return no_memory();
  if (n_labels) memcpy(classes, labels, n_labels * sizeof(int64_t));
  qsort(classes, n_labels, sizeof(int64_t), compare_i64);
  size_t k = 0;
  for (size_t i = 0; i < n_labels; ++i)
    if (k == 0 || classes[k - 1] != classes[i]) classes[k++] = classes[i];
  if (k < 2) {
    datamunge_free(classes);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: at least two classes are required");
  }
  if (n_labels > SIZE_MAX / k) {
    datamunge_free(classes);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multinomial_logistic: class indicator dimensions exceed capacity");
  }
  double* counts = (double*)datamunge_calloc(n_labels * k, sizeof(double));
  if (!counts) {
    datamunge_free(classes);
    return no_memory();
  }
  for (size_t i = 0; i < n_labels; ++i) {
    size_t lo = 0, hi = k;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (classes[mid] < labels[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    counts[i * k + lo] = 1;
  }
  const datamunge_status st = fit_multinomial(design, datamunge_cmat_f64_of(counts, n_labels, k), classes, k, &opt, out);
  datamunge_free(counts);
  return st;
}

datamunge_status datamunge_stats_multinomial_logistic_counts(datamunge_cmat_f64 design, datamunge_cmat_f64 counts,
                                                             const datamunge_stats_MultinomialLogisticOptions* options,
                                                             datamunge_stats_MultinomialLogisticResult* out) {
  const datamunge_stats_MultinomialLogisticOptions opt =
      options ? *options : datamunge_stats_MultinomialLogisticOptions_default();
  const size_t k = counts.cols;
  int64_t* classes = (int64_t*)datamunge_alloc((k ? k : 1) * sizeof(int64_t));
  if (!classes) return no_memory();
  for (size_t c = 0; c < k; ++c) classes[c] = (int64_t)c;
  return fit_multinomial(design, counts, classes, k, &opt, out);
}
