/** @file rvm.c
 *  @brief RVM kernels, posterior solves, fixed-point hyperparameter updates and predictive checks. */
#include <datamunge/algorithms/rvm.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_RVMOptions datamunge_algorithms_RVMOptions_default(void) {
  datamunge_algorithms_RVMOptions o;
  o.gamma = 1;
  o.max_iterations = 200;
  o.prune_threshold = 1e9;
  o.tolerance = 1e-4;
  o.max_samples = 256;
  o.max_matrix_entries = 1000000;
  o.max_updates = 1000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_RVMRun_clear(datamunge_algorithms_RVMRun* run) {
  size_t i;
  if (!run) return;
  for (i = 0; i < run->step_count; ++i) datamunge_free(run->steps[i].alpha_before);
  datamunge_free(run->steps);
  datamunge_free(run->centers);
  datamunge_free(run->weights);
  datamunge_free(run->relevant);
  datamunge_free(run->alpha);
  datamunge_free(run->covariance);
  memset(run, 0, sizeof *run);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "RVM: out of memory");
}

/** @brief Finite representable output. */
static datamunge_status narrow(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: numerical range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/** @brief Gaussian basis with scaled distance terms; very distant points give zero. */
static long double kernel(const double* a, const double* b, size_t size, double gamma) {
  long double exponent = 0;
  size_t i;
  for (i = 0; i < size; ++i) {
    const long double d = (long double)a[i] - b[i];
    const long double term = sqrtl((long double)gamma) * fabsl(d);
    if (!isfinite(term) || term > sqrtl(LDBL_MAX)) return 0;
    exponent += term * term;
    if (!isfinite(exponent)) return 0;
  }
  return expl(-exponent);
}

static datamunge_status validate(const double* const* x, const size_t* sizes, size_t n, const double* t,
                                 size_t nt, const datamunge_algorithms_RVMOptions* o) {
  size_t i, j, d;
  const size_t max = SIZE_MAX;
  if (n == 0 || sizes[0] == 0 || nt != n || !isfinite(o->gamma) || o->gamma <= 0 || !isfinite(o->tolerance) ||
      o->tolerance < 0 || !isfinite(o->prune_threshold) || o->prune_threshold <= 1 ||
      !isfinite(o->prune_threshold * 10))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: inputs/controls");
  d = sizes[0];
  if ((o->max_samples && n > o->max_samples) || n == max || n + 1 > max / (n + 1) ||
      (o->max_matrix_entries && (n + 1) * (n + 1) > o->max_matrix_entries) ||
      (o->max_updates && o->max_iterations > o->max_updates) || d > max / n ||
      (o->max_matrix_entries && n * d > o->max_matrix_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RVM: complete geometry/update policy");
  for (i = 0; i < n; ++i) {
    if (sizes[i] != d || !isfinite(t[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: row/target shape");
    for (j = 0; j < sizes[i]; ++j)
      if (!isfinite(x[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: finite inputs");
  }
  return DATAMUNGE_OK;
}

/** @brief Posterior workspace for up to m selected columns. */
typedef struct PosteriorWork {
  long double* precision; /* m x m */
  long double* factor;    /* m x m */
  long double* b;         /* m */
  long double* unit;      /* m */
  long double* column;    /* m */
} PosteriorWork;

/** @brief Factors and solves one selected-column posterior into mean (k) and covariance (k x k). */
static datamunge_status posterior(const long double* gram, size_t stride, const long double* rhs,
                                  const long double* alpha, long double beta, const size_t* active, size_t k,
                                  PosteriorWork* w, long double* mean, long double* covariance) {
  size_t i, j;
  int ok = 0;
  for (i = 0; i < k; ++i) {
    w->b[i] = beta * rhs[active[i]];
    if (!isfinite(w->b[i])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: rhs range");
    for (j = 0; j < k; ++j) {
      w->precision[i * k + j] = beta * gram[active[i] * stride + active[j]] + (i == j ? alpha[active[i]] : 0);
      if (!isfinite(w->precision[i * k + j])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: precision range");
    }
  }
  memset(w->factor, 0, k * k * sizeof(long double));
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(w->precision, k, k),
                                             datamunge_mat_ld_of(w->factor, k, k), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: non-SPD posterior");
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(w->factor, k, k), ok,
                                                                datamunge_cvec_ld_of(w->b, k),
                                                                datamunge_vec_ld_of(mean, k)));
  for (j = 0; j < k; ++j) {
    memset(w->unit, 0, k * sizeof(long double));
    w->unit[j] = 1;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(w->factor, k, k), ok,
                                                                  datamunge_cvec_ld_of(w->unit, k),
                                                                  datamunge_vec_ld_of(w->column, k)));
    for (i = 0; i < k; ++i) covariance[i * k + j] = w->column[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Appends a step slot, growing the array. */
static datamunge_status push_step(datamunge_algorithms_RVMRun* run, size_t* capacity, size_t m,
                                  datamunge_algorithms_RVMStep** out) {
  datamunge_algorithms_RVMStep* step;
  double* block;
  if (run->step_count == *capacity) {
    const size_t cap = *capacity ? 2 * *capacity : 8;
    datamunge_algorithms_RVMStep* grown =
        (datamunge_algorithms_RVMStep*)datamunge_realloc(run->steps, cap * sizeof(datamunge_algorithms_RVMStep));
    if (!grown) return no_memory();
    run->steps = grown;
    *capacity = cap;
  }
  block = (double*)datamunge_alloc(5 * m * sizeof(double));
  if (!block) return no_memory();
  step = &run->steps[run->step_count++];
  memset(step, 0, sizeof *step);
  step->alpha_before = block;
  step->alpha_after = block + m;
  step->mean = block + 2 * m;
  step->covariance_diagonal = block + 3 * m;
  step->effective_parameters = block + 4 * m;
  *out = step;
  return DATAMUNGE_OK;
}

/** @brief Full-basis updates and the final active-basis refit (run is zeroed by the caller). */
static datamunge_status train(const double* const* x, const size_t* sizes, size_t n, const double* t,
                              const datamunge_algorithms_RVMOptions* o, int capture,
                              datamunge_algorithms_RVMRun* out, long double* ws, size_t* active) {
  const size_t m = n + 1, d = sizes[0];
  long double *phi = ws, *gram = phi + n * m, *rhs = gram + m * m, *alpha = rhs + m, *pmean = alpha + m,
              *pcov = pmean + m;
  PosteriorWork w;
  long double mean = 0, variance = 0, beta;
  size_t i, j, a, b, it, retained = 0, capacity = 0, k;
  w.precision = pcov + m * m;
  w.factor = w.precision + m * m;
  w.b = w.factor + m * m;
  w.unit = w.b + m;
  w.column = w.unit + m;

  out->sample_count = n;
  out->dimension = d;
  out->basis_size = m;
  out->gamma = o->gamma;
  out->beta = 1;
  out->centers = (double*)datamunge_alloc(n * d * sizeof(double));
  out->weights = (double*)datamunge_calloc(m, sizeof(double));
  out->relevant = (char*)datamunge_calloc(n, 1);
  out->alpha = (double*)datamunge_alloc(m * sizeof(double));
  out->covariance = (double*)datamunge_calloc(m * m, sizeof(double));
  if (!out->centers || !out->weights || !out->relevant || !out->alpha || !out->covariance) return no_memory();
  for (i = 0; i < n; ++i) memcpy(out->centers + i * d, x[i], d * sizeof(double));

  for (i = 0; i < n * m; ++i) phi[i] = 1;
  for (i = 0; i < m * m; ++i) gram[i] = 0;
  for (i = 0; i < m; ++i) {
    rhs[i] = 0;
    alpha[i] = 1;
  }
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) phi[i * m + j + 1] = kernel(x[i], x[j], d, o->gamma);
  for (a = 0; a < m; ++a) {
    for (i = 0; i < n; ++i) rhs[a] += phi[i * m + a] * t[i];
    for (b = 0; b < m; ++b)
      for (i = 0; i < n; ++i) gram[a * m + b] += phi[i * m + a] * phi[i * m + b];
  }
  for (i = 0; i < n; ++i) mean += (long double)t[i] / n;
  for (i = 0; i < n; ++i) {
    const long double dv = (long double)t[i] - mean;
    variance += dv * dv;
  }
  variance /= n > 1 ? n - 1 : 1;
  beta = 1 / (0.1L * variance + 1e-9L);
  if (!(beta > 0) || !isfinite(beta)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: initial precision range");
  for (i = 0; i < m; ++i) active[i] = i;

  for (it = 0; it < o->max_iterations; ++it) {
    datamunge_algorithms_RVMStep* step = NULL;
    long double change = 0, sum = 0, error = 0;
    if (capture) {
      size_t count;
      if (m > (SIZE_MAX - 1) / 5) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RVM: capture geometry");
      count = 1 + 5 * m;
      if (count > SIZE_MAX - retained ||
          (o->max_trace_entries && (retained > o->max_trace_entries || count > o->max_trace_entries - retained)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RVM: trace policy");
      retained += count;
    }
    DATAMUNGE_TRY(posterior(gram, m, rhs, alpha, beta, active, m, &w, pmean, pcov));
    ++out->posterior_solves;
    if (capture) {
      DATAMUNGE_TRY(push_step(out, &capacity, m, &step));
      step->iteration = it + 1;
      DATAMUNGE_TRY(narrow(beta, &step->beta_before));
      for (j = 0; j < m; ++j) DATAMUNGE_TRY(narrow(alpha[j], &step->alpha_before[j]));
    }
    for (j = 0; j < m; ++j) {
      long double g = 1 - alpha[j] * pcov[j * m + j], next, lc;
      if (!isfinite(g) || g < -1e-7L || g > 1 + 1e-7L)
        return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: effective parameter range");
      {
        const long double c = g < 0.L ? 0.L : g;
        g = 1.L < c ? 1.L : c;
      }
      sum += g;
      next = pmean[j] * pmean[j] > 1e-300L ? g / (pmean[j] * pmean[j]) : (long double)o->prune_threshold * 10;
      if (!(next > 0) || !isfinite(next) || next > DBL_MAX) next = (long double)o->prune_threshold * 10;
      lc = fabsl(logl(next + 1e-300L) - logl(alpha[j] + 1e-300L));
      change = change < lc ? lc : change;
      alpha[j] = next;
      if (capture) {
        DATAMUNGE_TRY(narrow(pmean[j], &step->mean[j]));
        DATAMUNGE_TRY(narrow(pcov[j * m + j], &step->covariance_diagonal[j]));
        DATAMUNGE_TRY(narrow(g, &step->effective_parameters[j]));
        DATAMUNGE_TRY(narrow(next, &step->alpha_after[j]));
      }
    }
    for (i = 0; i < n; ++i) {
      long double prediction = 0, dv;
      for (j = 0; j < m; ++j) prediction += phi[i * m + j] * pmean[j];
      dv = (long double)t[i] - prediction;
      error += dv * dv;
    }
    beta = ((long double)n - sum) / (error + 1e-12L);
    if (!(beta > 0) || !isfinite(beta) || beta > DBL_MAX) beta = 1 / (variance + 1e-9L);
    out->iterations = it + 1;
    if (capture) {
      DATAMUNGE_TRY(narrow(beta, &step->beta_after));
      DATAMUNGE_TRY(narrow(error, &step->squared_error));
      DATAMUNGE_TRY(narrow(change, &step->maximum_log_change));
    }
    if (change < o->tolerance && it > 1) {
      out->converged = 1;
      break;
    }
  }
  k = 0;
  active[k++] = 0;
  for (j = 0; j < n; ++j)
    if (alpha[j + 1] < o->prune_threshold) {
      out->relevant[j] = 1;
      active[k++] = j + 1;
    }
  out->num_relevance_vectors = k - 1;
  DATAMUNGE_TRY(narrow(beta, &out->beta));
  if (!(out->beta > 0)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: reported noise precision underflow");
  for (j = 0; j < m; ++j) {
    double value = 0;
    DATAMUNGE_TRY(narrow(alpha[j], &value));
    if (!(value > 0)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: reported prior precision underflow");
    out->alpha[j] = value;
  }
  for (j = 0; j < m; ++j) alpha[j] = out->alpha[j];
  beta = out->beta;
  DATAMUNGE_TRY(posterior(gram, m, rhs, alpha, beta, active, k, &w, pmean, pcov));
  ++out->posterior_solves;
  for (i = 0; i < k; ++i) {
    DATAMUNGE_TRY(narrow(pmean[i], &out->weights[active[i]]));
    for (j = 0; j < k; ++j)
      DATAMUNGE_TRY(narrow((pcov[i * k + j] + pcov[j * k + i]) / 2, &out->covariance[active[i] * m + active[j]]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rvm_train(const double* const* inputs, const size_t* input_sizes, size_t n,
                                                const double* targets, size_t target_count,
                                                const datamunge_algorithms_RVMOptions* options, int capture,
                                                datamunge_algorithms_RVMRun* run) {
  const datamunge_algorithms_RVMOptions defaults = datamunge_algorithms_RVMOptions_default();
  const datamunge_algorithms_RVMOptions* o = options ? options : &defaults;
  datamunge_algorithms_RVMRun result;
  long double* ws;
  size_t* active;
  size_t m;
  datamunge_status status;
  memset(run, 0, sizeof *run);
  DATAMUNGE_TRY(validate(inputs, input_sizes, n, targets, target_count, o));
  m = n + 1;
  if (m > SIZE_MAX / sizeof(long double) / (n + 6 * m + 8)) return no_memory();
  ws = (long double*)datamunge_alloc((n * m + 4 * m * m + 7 * m) * sizeof(long double));
  active = (size_t*)datamunge_alloc(m * sizeof(size_t));
  if (!ws || !active) {
    datamunge_free(ws);
    datamunge_free(active);
    return no_memory();
  }
  memset(&result, 0, sizeof result);
  status = train(inputs, input_sizes, n, targets, o, capture, &result, ws, active);
  datamunge_free(ws);
  datamunge_free(active);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_RVMRun_clear(&result);
    return status;
  }
  *run = result;
  return DATAMUNGE_OK;
}

/** @brief Validates a model and fills its bias-first active basis f (weight_count values). */
static datamunge_status features(const datamunge_algorithms_RVMModelView* m, const double* x, size_t x_size,
                                 long double* f) {
  size_t j, i, count = 0;
  if (m->center_count == 0 || m->center_sizes[0] == 0 || x_size != m->center_sizes[0] ||
      m->weight_count != m->center_count + 1 || m->relevant_count != m->center_count || !isfinite(m->gamma) ||
      m->gamma <= 0 || !isfinite(m->beta) || m->beta <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: model/input shape");
  for (i = 0; i < x_size; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: input finite");
  for (i = 0; i < m->weight_count; ++i)
    if (!isfinite(m->weights[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: weights finite");
  memset(f, 0, m->weight_count * sizeof(long double));
  f[0] = 1;
  for (j = 0; j < m->center_count; ++j) {
    if (m->center_sizes[j] != x_size || (m->relevant[j] != 0 && m->relevant[j] != 1) ||
        (!m->relevant[j] && m->weights[j + 1] != 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: center/activity shape");
    for (i = 0; i < m->center_sizes[j]; ++i)
      if (!isfinite(m->centers[j][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: center finite");
    if (m->relevant[j]) {
      ++count;
      f[j + 1] = kernel(x, m->centers[j], x_size, m->gamma);
    }
  }
  if (count != m->num_relevance_vectors) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: active count");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rvm_predict(const datamunge_algorithms_RVMModelView* model, const double* x,
                                                  size_t x_size, double* out) {
  long double* f;
  long double y = 0;
  size_t j;
  datamunge_status status;
  f = (long double*)datamunge_alloc((model->weight_count ? model->weight_count : 1) * sizeof(long double));
  if (!f) return no_memory();
  status = features(model, x, x_size, f);
  if (status == DATAMUNGE_OK) {
    for (j = 0; j < model->weight_count; ++j) y += f[j] * model->weights[j];
    status = narrow(y, out);
  }
  datamunge_free(f);
  return status;
}

datamunge_status datamunge_algorithms_rvm_predictive(const datamunge_algorithms_RVMModelView* model,
                                                     const double* const* covariance, const size_t* covariance_sizes,
                                                     size_t covariance_rows, const double* x, size_t x_size,
                                                     datamunge_algorithms_RVMPrediction* out) {
  long double* f;
  long double variance = 0, absolute = 0, mean = 0, noise;
  size_t n, i, j;
  datamunge_status status;
  datamunge_algorithms_RVMPrediction r;
  f = (long double*)datamunge_alloc((model->weight_count ? model->weight_count : 1) * sizeof(long double));
  if (!f) return no_memory();
  status = features(model, x, x_size, f);
  n = model->weight_count;
  if (status == DATAMUNGE_OK && covariance_rows != n)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: covariance shape");
  for (i = 0; i < covariance_rows && status == DATAMUNGE_OK; ++i)
    if (covariance_sizes[i] != n) status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: covariance row shape");
  for (i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    mean += f[i] * model->weights[i];
    for (j = 0; j < n; ++j) {
      const double c = covariance[i][j];
      long double term;
      if (!isfinite(c) || c != covariance[j][i] ||
          ((!f[i] || !f[j]) && ((i && !model->relevant[i - 1]) || (j && !model->relevant[j - 1])) && c != 0)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RVM: covariance values");
        break;
      }
      term = f[i] * c * f[j];
      variance += term;
      absolute += fabsl(term);
    }
  }
  datamunge_free(f);
  DATAMUNGE_TRY(status);
  if (variance < -1e-12L * (1.L < absolute ? absolute : 1.L))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RVM: negative variance");
  variance = 0.L < variance ? variance : 0.L;
  noise = 1 / (long double)model->beta;
  DATAMUNGE_TRY(narrow(mean, &r.mean));
  DATAMUNGE_TRY(narrow(variance, &r.latent_variance));
  DATAMUNGE_TRY(narrow(noise, &r.noise_variance));
  DATAMUNGE_TRY(narrow(variance + noise, &r.variance));
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_rvm_sine_example(double inputs[41], double targets[41], double grid[201],
                                           double truth[201]) {
  const double pi = 3.141592653589793238462643383279502884;
  int i;
  for (i = 0; i <= 40; ++i) {
    const double x = 2 * pi * i / 40;
    inputs[i] = x;
    targets[i] = sin(x);
  }
  for (i = 0; i <= 200; ++i) {
    const double x = 2 * pi * i / 200;
    grid[i] = x;
    truth[i] = sin(x);
  }
}
