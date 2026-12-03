/** @file nonlinear_least_squares.c
 *  @brief Damped least squares, linearized covariance, and nuisance refits. */
#include <datamunge/stats/nonlinear_least_squares.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "nonlinear_least_squares: out of memory");
}

static void* alloc_n(size_t count, size_t size) {
  if (size != 0 && count > SIZE_MAX / size) return NULL;
  return datamunge_calloc(count == 0 ? 1 : count, size);
}

/* Weighted response and callbacks of one fit. */
typedef struct {
  const double* response;
  size_t n, p;
  datamunge_stats_NonlinearMeanFn mean;
  void* mean_user;
  const datamunge_stats_NonlinearLeastSquaresOptions* options;
  long double* weights;
  long double response_scale;
} Problem;

/* Predictions and working residuals at one parameter vector. */
typedef struct {
  double* mean;
  long double* residuals;
  long double ss;
} Evaluation;

static datamunge_status evaluation_init(Evaluation* e, size_t n) {
  e->mean = (double*)alloc_n(n, sizeof(double));
  e->residuals = (long double*)alloc_n(n, sizeof(long double));
  e->ss = 0;
  if (!e->mean || !e->residuals) {
    datamunge_free(e->mean);
    datamunge_free(e->residuals);
    e->mean = NULL;
    e->residuals = NULL;
    return no_memory();
  }
  return DATAMUNGE_OK;
}

static void evaluation_free(Evaluation* e) {
  datamunge_free(e->mean);
  datamunge_free(e->residuals);
  e->mean = NULL;
  e->residuals = NULL;
}

static datamunge_status evaluate(const Problem* pr, const double* parameters, Evaluation* e) {
  DATAMUNGE_TRY(pr->mean(pr->mean_user, parameters, pr->p, e->mean, pr->n));
  e->ss = 0;
  for (size_t i = 0; i < pr->n; ++i) e->residuals[i] = 0;
  for (size_t i = 0; i < pr->n; ++i) {
    if (!isfinite(e->mean[i])) {
      e->ss = INFINITY;
      break;
    }
    const long double residual = (long double)pr->response[i] - e->mean[i];
    e->residuals[i] = (residual / pr->response_scale) * pr->weights[i];
    e->ss += e->residuals[i] * e->residuals[i];
  }
  return DATAMUNGE_OK;
}

/* Derivative columns (n x nfree, row-major long double) for the free parameters. */
static datamunge_status jacobian(const Problem* pr, const double* parameters, const double* center,
                                 const size_t* free_idx, size_t nfree, long double* result) {
  const size_t n = pr->n, p = pr->p;
  datamunge_status st = DATAMUNGE_OK;
  if (pr->options->jacobian) {
    double* supplied = (double*)alloc_n(n * p == 0 ? 1 : n, p == 0 ? sizeof(double) : p * sizeof(double));
    if (!supplied) return no_memory();
    st = pr->options->jacobian(pr->options->jacobian_user, parameters, p, datamunge_mat_f64_of(supplied, n, p));
    if (st == DATAMUNGE_OK)
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < nfree; ++j)
          result[i * nfree + j] =
              ((long double)supplied[i * p + free_idx[j]] / pr->response_scale) * pr->weights[i];
    datamunge_free(supplied);
    if (st != DATAMUNGE_OK) return st;
  } else {
    double* perturbed = (double*)alloc_n(p, sizeof(double));
    double* plus = (double*)alloc_n(n, sizeof(double));
    double* minus = (double*)alloc_n(n, sizeof(double));
    if (!perturbed || !plus || !minus) {
      st = no_memory();
      goto fd_done;
    }
    memcpy(perturbed, parameters, p * sizeof(double));
    const double relative_step = cbrt(DBL_EPSILON);
    for (size_t j = 0; j < nfree; ++j) {
      const size_t column = free_idx[j];
      const double base = parameters[column];
      const double magnitude = fabs(base);
      const double step = relative_step * (1.0 < magnitude ? magnitude : 1.0);
      const double high = base + step;
      const double low = base - step;
      perturbed[column] = isfinite(high) ? high : base;
      if (isfinite(high)) {
        st = pr->mean(pr->mean_user, perturbed, p, plus, n);
        if (st != DATAMUNGE_OK) goto fd_done;
      } else {
        memcpy(plus, center, n * sizeof(double));
      }
      perturbed[column] = isfinite(low) ? low : base;
      if (isfinite(low)) {
        st = pr->mean(pr->mean_user, perturbed, p, minus, n);
        if (st != DATAMUNGE_OK) goto fd_done;
      } else {
        memcpy(minus, center, n * sizeof(double));
      }
      perturbed[column] = base;
      for (size_t i = 0; i < n; ++i) {
        const int plus_ok = isfinite(high) && isfinite(plus[i]);
        const int minus_ok = isfinite(low) && isfinite(minus[i]);
        if (!plus_ok && !minus_ok) {
          st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                               "nonlinear_least_squares: cannot evaluate a derivative at the iterate");
          goto fd_done;
        }
        const long double delta_y = (long double)(plus_ok ? plus[i] : center[i]) - (minus_ok ? minus[i] : center[i]);
        const long double delta_x = (long double)(plus_ok ? high : base) - (minus_ok ? low : base);
        result[i * nfree + j] = (delta_y / pr->response_scale) * pr->weights[i] / delta_x;
      }
    }
  fd_done:
    datamunge_free(perturbed);
    datamunge_free(plus);
    datamunge_free(minus);
    if (st != DATAMUNGE_OK) return st;
  }
  for (size_t k = 0; k < n * nfree; ++k)
    if (!isfinite(result[k]))
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "nonlinear_least_squares: nonfinite derivative at the iterate");
  return DATAMUNGE_OK;
}

/* Normalizes derivative columns; scales receives the undo factors. */
static void scale_jacobian(long double* jac, size_t rows, size_t cols, long double* scales) {
  for (size_t j = 0; j < cols; ++j) {
    scales[j] = 0;
    for (size_t i = 0; i < rows; ++i) scales[j] = hypotl(scales[j], jac[i * cols + j]);
    if (scales[j] == 0) scales[j] = 1;
    for (size_t i = 0; i < rows; ++i) jac[i * cols + j] /= scales[j];
  }
}

static long double normalized_score(const long double* jac, size_t rows, size_t cols, const Evaluation* current) {
  long double score = 0;
  for (size_t j = 0; j < cols; ++j) {
    long double dot = 0;
    for (size_t i = 0; i < rows; ++i) dot += jac[i * cols + j] * current->residuals[i];
    const long double a = fabsl(dot);
    score = score < a ? a : score;
  }
  const long double norm = sqrtl(current->ss);
  const long double floor_ = 16 * DBL_EPSILON * sqrtl((long double)rows);
  return norm <= floor_ ? 0 : score / norm;
}

/* Local solution: parameters (p, in/out) and the evaluation there (initialized by the caller). */
static datamunge_status fit(const Problem* pr, double* parameters, const size_t* free_idx, size_t nfree,
                            Evaluation* current) {
  const size_t n = pr->n, p = pr->p;
  DATAMUNGE_TRY(evaluate(pr, parameters, current));
  if (!isfinite(current->ss))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "nonlinear_least_squares: invalid mean at the current parameters");
  if (nfree == 0) return DATAMUNGE_OK;
  datamunge_status st = DATAMUNGE_OK;
  Evaluation next = {NULL, NULL, 0};
  long double* jac = (long double*)alloc_n(n, nfree * sizeof(long double));
  long double* scales = (long double*)alloc_n(nfree, sizeof(long double));
  long double* u = (long double*)alloc_n(n, nfree * sizeof(long double));
  long double* s = (long double*)alloc_n(nfree, sizeof(long double));
  long double* v = (long double*)alloc_n(nfree, nfree * sizeof(long double));
  long double* components = (long double*)alloc_n(nfree, sizeof(long double));
  long double* damped = (long double*)alloc_n(nfree, sizeof(long double));
  double* candidate = (double*)alloc_n(p, sizeof(double));
  if (!jac || !scales || !u || !s || !v || !components || !damped || !candidate) {
    st = no_memory();
    goto done;
  }
  st = evaluation_init(&next, n);
  if (st != DATAMUNGE_OK) goto done;
  long double damping = 1e-3L;
  size_t trials = 0;
  const size_t budget = pr->options->max_iterations;
  while (trials < budget) {
    st = jacobian(pr, parameters, current->mean, free_idx, nfree, jac);
    if (st != DATAMUNGE_OK) goto done;
    scale_jacobian(jac, n, nfree, scales);
    const long double score = normalized_score(jac, n, nfree, current);
    if (score <= pr->options->gradient_tolerance) goto done;
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(jac, n, nfree), 0.0L, 60, datamunge_mat_ld_of(u, n, nfree), s,
                                 datamunge_mat_ld_of(v, nfree, nfree), &info);
    if (st != DATAMUNGE_OK) goto done;
    if (!info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "nonlinear_least_squares: Jacobian SVD reached its sweep limit");
      goto done;
    }
    for (size_t j = 0; j < nfree; ++j) {
      components[j] = 0;
      for (size_t i = 0; i < n; ++i) components[j] += u[i * nfree + j] * current->residuals[i];
    }
    while (trials < budget) {
      ++trials;
      memcpy(candidate, parameters, p * sizeof(double));
      for (size_t j = 0; j < nfree; ++j) damped[j] = s[j] * components[j] / (s[j] * s[j] + damping);
      int valid = 1;
      for (size_t j = 0; j < nfree; ++j) {
        long double shift = 0;
        for (size_t k = 0; k < nfree; ++k) shift += v[j * nfree + k] * damped[k];
        const long double point = parameters[free_idx[j]] + shift / scales[j];
        if (isfinite(point) && fabsl(point) <= DBL_MAX)
          candidate[free_idx[j]] = (double)point;
        else
          valid = 0;
      }
      int same = 1;
      for (size_t k = 0; k < p; ++k)
        if (!(candidate[k] == parameters[k])) {
          same = 0;
          break;
        }
      if (valid && !same) {
        st = evaluate(pr, candidate, &next);
        if (st != DATAMUNGE_OK) goto done;
        if (next.ss < current->ss) {
          memcpy(parameters, candidate, p * sizeof(double));
          Evaluation tmp = *current;
          *current = next;
          next = tmp;
          const long double reduced = damping * .3L;
          damping = reduced < 1e-18L ? 1e-18L : reduced;
          break;
        }
      }
      damping *= 10;
      if (!isfinite(damping) || (valid && same)) {
        const long double tol = pr->options->gradient_tolerance;
        if (score <= (tol < 8e-8L ? 8e-8L : tol)) goto done;
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "nonlinear_least_squares: the solver stalled before reaching stationarity");
        goto done;
      }
    }
  }
  st = jacobian(pr, parameters, current->mean, free_idx, nfree, jac);
  if (st != DATAMUNGE_OK) goto done;
  scale_jacobian(jac, n, nfree, scales);
  if (normalized_score(jac, n, nfree, current) <= pr->options->gradient_tolerance) goto done;
  st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "nonlinear_least_squares: iteration budget exhausted");
done:
  evaluation_free(&next);
  datamunge_free(jac);
  datamunge_free(scales);
  datamunge_free(u);
  datamunge_free(s);
  datamunge_free(v);
  datamunge_free(components);
  datamunge_free(damped);
  datamunge_free(candidate);
  return st;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "nonlinear_least_squares: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* State of one profile request. */
typedef struct {
  const Problem* pr;
  const double* parameters; /* fitted */
  size_t parameter;
  double estimate;
  long double baseline;
  const size_t* nuisance;
  size_t nuisance_size;
  double* start;
  Evaluation eval;
} Profile;

static datamunge_status profile_fn(void* user, double fixed, double* out) {
  Profile* pf = (Profile*)user;
  if (fixed == pf->estimate) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  memcpy(pf->start, pf->parameters, pf->pr->p * sizeof(double));
  pf->start[pf->parameter] = fixed;
  if (pf->nuisance_size == 0) {
    DATAMUNGE_TRY(evaluate(pf->pr, pf->start, &pf->eval));
  } else {
    DATAMUNGE_TRY(fit(pf->pr, pf->start, pf->nuisance, pf->nuisance_size, &pf->eval));
  }
  const long double restricted_ss = pf->eval.ss;
  const long double relative_change = (restricted_ss - pf->baseline) / pf->baseline;
  if (relative_change < 0 && relative_change >= -64 * DBL_EPSILON) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = (double)(-.5L * pf->pr->n * log1pl(relative_change));
  return DATAMUNGE_OK;
}

datamunge_stats_NonlinearLeastSquaresOptions datamunge_stats_NonlinearLeastSquaresOptions_default(void) {
  datamunge_stats_NonlinearLeastSquaresOptions o;
  memset(&o, 0, sizeof o);
  o.max_iterations = 300;
  o.gradient_tolerance = 1e-8;
  return o;
}

static int positive(double x) { return x > 0 && isfinite(x); }

datamunge_status datamunge_stats_nonlinear_least_squares(
    const double* response, size_t n, const double* initial, size_t p, datamunge_stats_NonlinearMeanFn mean,
    void* mean_user, const datamunge_stats_NonlinearLeastSquaresOptions* options, double* parameters,
    datamunge_mat_f64 covariance, double* fitted, double* residuals,
    datamunge_stats_ProfileLikelihoodInterval* intervals, datamunge_stats_NonlinearLeastSquaresResult* out) {
  int ok = p != 0 && n > p && mean != NULL;
  for (size_t i = 0; ok && i < n; ++i) ok = isfinite(response[i]);
  for (size_t i = 0; ok && i < p; ++i) ok = isfinite(initial[i]);
  if (ok && options->weights_size != 0 && options->weights_size != n) ok = 0;
  for (size_t i = 0; ok && i < options->weights_size; ++i) ok = positive(options->weights[i]);
  if (ok && (options->max_iterations == 0 || !positive(options->gradient_tolerance) ||
             options->gradient_tolerance >= 1))
    ok = 0;
  for (size_t k = 0; ok && k < options->profiles_size; ++k) ok = options->profiles[k].parameter < p;
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "nonlinear_least_squares: invalid response, parameters, weights, or controls");
  double max_weight = 1;
  if (options->weights_size != 0) {
    max_weight = options->weights[0];
    for (size_t i = 1; i < options->weights_size; ++i)
      if (max_weight < options->weights[i]) max_weight = options->weights[i];
  }
  datamunge_status st = DATAMUNGE_OK;
  Problem pr;
  pr.response = response;
  pr.n = n;
  pr.p = p;
  pr.mean = mean;
  pr.mean_user = mean_user;
  pr.options = options;
  pr.response_scale = 0;
  pr.weights = (long double*)alloc_n(n, sizeof(long double));
  size_t* columns = (size_t*)alloc_n(p, sizeof(size_t));
  size_t* nuisance = (size_t*)alloc_n(p, sizeof(size_t));
  long double* jac = (long double*)alloc_n(n, p * sizeof(long double));
  long double* scales = (long double*)alloc_n(p, sizeof(long double));
  long double* u = (long double*)alloc_n(n, p * sizeof(long double));
  long double* s = (long double*)alloc_n(p, sizeof(long double));
  long double* v = (long double*)alloc_n(p, p * sizeof(long double));
  double* start = (double*)alloc_n(p, sizeof(double));
  Evaluation sol = {NULL, NULL, 0}, peval = {NULL, NULL, 0};
  if (!pr.weights || !columns || !nuisance || !jac || !scales || !u || !s || !v || !start) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    pr.weights[i] = 1;
    const long double a = fabsl((long double)response[i]);
    pr.response_scale = pr.response_scale < a ? a : pr.response_scale;
    if (options->weights_size != 0) pr.weights[i] = sqrtl((long double)options->weights[i] / max_weight);
  }
  if (pr.response_scale == 0) pr.response_scale = 1;
  for (size_t j = 0; j < p; ++j) columns[j] = j;
  st = evaluation_init(&sol, n);
  if (st != DATAMUNGE_OK) goto done;
  st = evaluation_init(&peval, n);
  if (st != DATAMUNGE_OK) goto done;
  memcpy(parameters, initial, p * sizeof(double));
  st = fit(&pr, parameters, columns, p, &sol);
  if (st != DATAMUNGE_OK) goto done;
  st = jacobian(&pr, parameters, sol.mean, columns, p, jac);
  if (st != DATAMUNGE_OK) goto done;
  scale_jacobian(jac, n, p, scales);
  {
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(jac, n, p), 0.0L, 60, datamunge_mat_ld_of(u, n, p), s,
                                 datamunge_mat_ld_of(v, p, p), &info);
    if (st != DATAMUNGE_OK) goto done;
    const long double cutoff = (long double)n * DBL_EPSILON;
    if (datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, cutoff) != p || !info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "nonlinear_least_squares: Jacobian does not identify all parameters at the fit");
      goto done;
    }
  }
  {
    const long double scaled_variance = sol.ss / (n - p);
    const long double sum_sq = sol.ss * pr.response_scale * pr.response_scale * max_weight;
    st = output(sum_sq, &out->residual_sum_squares);
    if (st != DATAMUNGE_OK) goto done;
    st = output(sum_sq / (n - p), &out->residual_variance);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(fitted, sol.mean, n * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
      st = output((long double)response[i] - fitted[i], &residuals[i]);
      if (st != DATAMUNGE_OK) goto done;
    }
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j < p; ++j)
        covariance.data[(ptrdiff_t)i * covariance.row_stride + (ptrdiff_t)j * covariance.col_stride] = 0.0;
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j <= i; ++j) {
        long double entry = 0;
        for (size_t k = 0; k < p; ++k) entry += (v[i * p + k] / s[k]) * (v[j * p + k] / s[k]);
        double value = 0;
        st = output(entry * scaled_variance / scales[i] / scales[j], &value);
        if (st != DATAMUNGE_OK) goto done;
        covariance.data[(ptrdiff_t)i * covariance.row_stride + (ptrdiff_t)j * covariance.col_stride] = value;
        covariance.data[(ptrdiff_t)j * covariance.row_stride + (ptrdiff_t)i * covariance.col_stride] = value;
      }
  }
  for (size_t r = 0; r < options->profiles_size; ++r) {
    const datamunge_stats_NonlinearProfileRequest* request = &options->profiles[r];
    const long double baseline = sol.ss;
    const double floor_ = 16 * DBL_EPSILON;
    if (baseline <= n * floor_ * floor_) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "nonlinear_least_squares: positive residual dispersion is needed for profiling");
      goto done;
    }
    size_t m = 0;
    for (size_t j = 0; j < p; ++j)
      if (j != request->parameter) nuisance[m++] = j;
    Profile pf;
    pf.pr = &pr;
    pf.parameters = parameters;
    pf.parameter = request->parameter;
    pf.estimate = parameters[request->parameter];
    pf.baseline = baseline;
    pf.nuisance = nuisance;
    pf.nuisance_size = m;
    pf.start = start;
    pf.eval = peval;
    st = datamunge_stats_profile_likelihood_interval(pf.estimate, profile_fn, &pf, &request->options,
                                                     &intervals[r]);
    peval = pf.eval;
    if (st != DATAMUNGE_OK) goto done;
  }
done:
  evaluation_free(&sol);
  evaluation_free(&peval);
  datamunge_free(pr.weights);
  datamunge_free(columns);
  datamunge_free(nuisance);
  datamunge_free(jac);
  datamunge_free(scales);
  datamunge_free(u);
  datamunge_free(s);
  datamunge_free(v);
  datamunge_free(start);
  return st;
}
