/** @file gaussian_hmm.c
 *  @brief Gaussian-emission HMMs and discrete HMM sampling (C port of gaussian_hmm.cpp).
 *
 *  The quantile start sorts with a stable merge sort (std::sort before; equal values such as
 *  -0.0 and +0.0 keep input order). sample_hmm draws with a cumulative-weight roulette over
 *  uniform01() instead of std::discrete_distribution.
 */
#include <datamunge/algorithms/gaussian_hmm.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define GHMM_PI 3.141592653589793238462643383279502884

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double normal_pdf(double x, double mu, double sd) {
  const double z = (x - mu) / sd;
  return exp(-0.5 * z * z) / (sd * sqrt(2.0 * GHMM_PI));
}

/* std::max(a, b) */
static double dmax(double a, double b) { return a < b ? b : a; }

datamunge_algorithms_GaussianHmmOptions datamunge_algorithms_GaussianHmmOptions_default(void) {
  datamunge_algorithms_GaussianHmmOptions o;
  o.max_iterations = 500;
  o.tolerance = 1e-8;
  o.min_sd = 1e-3;
  o.independent = false;
  return o;
}

void datamunge_algorithms_GaussianHmm_free(datamunge_algorithms_GaussianHmm* m) {
  if (!m) return;
  datamunge_free(m->initial);
  memset(m, 0, sizeof *m);
}

void datamunge_algorithms_GaussianHmmFit_free(datamunge_algorithms_GaussianHmmFit* f) {
  if (!f) return;
  datamunge_algorithms_GaussianHmm_free(&f->model);
  datamunge_free(f->log_likelihood_history);
  memset(f, 0, sizeof *f);
}

void datamunge_algorithms_HmmSample_free(datamunge_algorithms_HmmSample* s) {
  if (!s) return;
  datamunge_free(s->states);
  datamunge_free(s->observations);
  memset(s, 0, sizeof *s);
}

/* Allocates an owned K-state model in one block. */
static datamunge_status model_alloc(size_t K, datamunge_algorithms_GaussianHmm* m) {
  memset(m, 0, sizeof *m);
  if (K > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  if (K + 3 > SIZE_MAX / sizeof(double) / K) return oom();
  double* block = (double*)datamunge_alloc(K * (K + 3) * sizeof(double));
  if (!block) return oom();
  m->states = K;
  m->initial = block;
  m->transition = block + K;
  m->mean = block + K + K * K;
  m->sd = block + 2 * K + K * K;
  return DATAMUNGE_OK;
}

static void merge_sort(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(a, tmp, h);
  merge_sort(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof(double));
}

datamunge_status datamunge_algorithms_gaussian_hmm_initial(const double* x, size_t n, size_t K,
                                                           datamunge_algorithms_GaussianHmm* out) {
  memset(out, 0, sizeof *out);
  if (n == 0 || K == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_hmm_initial: need data and K > 0");
  double* sorted = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (n > (size_t)-1 / (2 * sizeof(double)) || !sorted) {
    datamunge_free(sorted);
    return oom();
  }
  memcpy(sorted, x, n * sizeof(double));
  merge_sort(sorted, sorted + n, n);
  double mean = 0.0, var = 0.0;
  for (size_t t = 0; t < n; ++t) mean += x[t] / (double)n;
  for (size_t t = 0; t < n; ++t) var += (x[t] - mean) * (x[t] - mean) / (double)n;
  datamunge_algorithms_GaussianHmm m;
  const datamunge_status st = model_alloc(K, &m);
  if (st != DATAMUNGE_OK) {
    datamunge_free(sorted);
    return st;
  }
  const double off = K > 1 ? 0.2 / (double)(K - 1) : 1.0;
  for (size_t i = 0; i < K; ++i) {
    m.initial[i] = 1.0 / (double)K;
    for (size_t j = 0; j < K; ++j) m.transition[i * K + j] = off;
  }
  for (size_t i = 0; i < K; ++i) {
    if (K > 1) m.transition[i * K + i] = 0.8;
    const size_t idx = (size_t)(((double)i + 0.5) / (double)K * (double)n);
    m.mean[i] = sorted[n - 1 < idx ? n - 1 : idx];
    m.sd[i] = dmax(sqrt(var) / (double)K, 1e-3);
  }
  datamunge_free(sorted);
  *out = m;
  return DATAMUNGE_OK;
}

/* Scaled forward-backward workspace (T x K tables). */
typedef struct pass {
  double* alpha;
  double* beta;
  double* emit;
  double* scale;
  double log_likelihood;
} pass;

static datamunge_status pass_alloc(pass* p, size_t T, size_t K) {
  memset(p, 0, sizeof *p);
  if (K != 0 && T > (size_t)-1 / sizeof(double) / K / 3) return oom();
  p->alpha = (double*)datamunge_alloc(3 * T * K * sizeof(double));
  p->scale = (double*)datamunge_alloc(T * sizeof(double));
  if (!p->alpha || !p->scale) {
    datamunge_free(p->alpha);
    datamunge_free(p->scale);
    return oom();
  }
  p->beta = p->alpha + T * K;
  p->emit = p->beta + T * K;
  return DATAMUNGE_OK;
}

static void pass_free(pass* p) {
  datamunge_free(p->alpha);
  datamunge_free(p->scale);
}

static void forward_backward(const datamunge_algorithms_GaussianHmm* m, const double* x, size_t T, pass* p) {
  const size_t K = m->states;
  const double* A = m->transition;
  p->log_likelihood = 0.0;
  for (size_t t = 0; t < T; ++t)
    for (size_t i = 0; i < K; ++i) p->emit[t * K + i] = dmax(normal_pdf(x[t], m->mean[i], m->sd[i]), 1e-300);
  for (size_t t = 0; t < T; ++t) {
    double c = 0.0;
    for (size_t j = 0; j < K; ++j) {
      double s = 0.0;
      if (t == 0) s = m->initial[j];
      else
        for (size_t i = 0; i < K; ++i) s += p->alpha[(t - 1) * K + i] * A[i * K + j];
      p->alpha[t * K + j] = s * p->emit[t * K + j];
      c += p->alpha[t * K + j];
    }
    for (size_t j = 0; j < K; ++j) p->alpha[t * K + j] /= c;
    p->scale[t] = c;
    p->log_likelihood += log(c);
  }
  for (size_t i = 0; i < K; ++i) p->beta[(T - 1) * K + i] = 1.0;
  for (size_t t = T - 1; t-- > 0;)
    for (size_t i = 0; i < K; ++i) {
      double s = 0.0;
      for (size_t j = 0; j < K; ++j) s += A[i * K + j] * p->emit[(t + 1) * K + j] * p->beta[(t + 1) * K + j];
      p->beta[t * K + i] = s / p->scale[t + 1];
    }
}

/* gamma[t][i] = alpha * beta normalised per row. */
static void posteriors(const pass* p, size_t T, size_t K, double* g) {
  for (size_t t = 0; t < T; ++t) {
    double s = 0.0;
    for (size_t i = 0; i < K; ++i) s += g[t * K + i] = p->alpha[t * K + i] * p->beta[t * K + i];
    for (size_t i = 0; i < K; ++i) g[t * K + i] /= s;
  }
}

static datamunge_status check_model(const datamunge_algorithms_GaussianHmm* m) {
  if (m->states == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianHmm: inconsistent sizes");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gaussian_hmm_posteriors(const datamunge_algorithms_GaussianHmm* model,
                                                              const double* x, size_t n, double* out,
                                                              double* log_likelihood) {
  DATAMUNGE_TRY(check_model(model));
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_hmm_posteriors: empty series");
  pass p;
  DATAMUNGE_TRY(pass_alloc(&p, n, model->states));
  forward_backward(model, x, n, &p);
  posteriors(&p, n, model->states, out);
  if (log_likelihood) *log_likelihood = p.log_likelihood;
  pass_free(&p);
  return DATAMUNGE_OK;
}

static datamunge_status em(const double* x, size_t T, const datamunge_algorithms_GaussianHmmOptions* options,
                           datamunge_algorithms_GaussianHmmFit* fit, pass* p, double* gamma, double* xi_sum, double* xi,
                           double* occupancy, double* occupancy_all) {
  datamunge_algorithms_GaussianHmm* m = &fit->model;
  const size_t K = m->states;
  size_t cap = 0;
  double previous = -INFINITY;
  for (size_t iter = 0; iter < options->max_iterations; ++iter) {
    forward_backward(m, x, T, p);
    if (fit->history_count == cap) {
      const size_t c = cap ? 2 * cap : 16;
      double* h = (double*)datamunge_realloc(fit->log_likelihood_history, c * sizeof(double));
      if (!h) return oom();
      fit->log_likelihood_history = h;
      cap = c;
    }
    fit->log_likelihood_history[fit->history_count++] = p->log_likelihood;
    fit->iterations = iter + 1;
    posteriors(p, T, K, gamma);
    for (size_t k = 0; k < K * K; ++k) xi_sum[k] = 0.0;
    for (size_t t = 0; t + 1 < T; ++t) {
      double s = 0.0;
      for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j < K; ++j)
          s += xi[i * K + j] = p->alpha[t * K + i] * m->transition[i * K + j] * p->emit[(t + 1) * K + j] *
                               p->beta[(t + 1) * K + j];
      for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j < K; ++j) xi_sum[i * K + j] += xi[i * K + j] / s;
    }
    for (size_t i = 0; i < K; ++i) occupancy[i] = occupancy_all[i] = 0.0;
    for (size_t t = 0; t < T; ++t)
      for (size_t i = 0; i < K; ++i) {
        occupancy_all[i] += gamma[t * K + i];
        if (t + 1 < T) occupancy[i] += gamma[t * K + i];
      }
    if (options->independent) {
      for (size_t i = 0; i < K; ++i) {
        m->initial[i] = occupancy_all[i] / (double)T;
        for (size_t r = 0; r < K; ++r) m->transition[r * K + i] = m->initial[i];
      }
    } else {
      memcpy(m->initial, gamma, K * sizeof(double));
      for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j < K; ++j)
          m->transition[i * K + j] = occupancy[i] > 0 ? xi_sum[i * K + j] / occupancy[i] : 1.0 / (double)K;
    }
    for (size_t i = 0; i < K; ++i) {
      double mu = 0.0, var = 0.0;
      for (size_t t = 0; t < T; ++t) mu += gamma[t * K + i] * x[t];
      mu /= occupancy_all[i];
      for (size_t t = 0; t < T; ++t) var += gamma[t * K + i] * (x[t] - mu) * (x[t] - mu);
      m->mean[i] = mu;
      m->sd[i] = dmax(sqrt(var / occupancy_all[i]), options->min_sd);
    }
    if (iter > 0 && p->log_likelihood - previous < options->tolerance) break;
    previous = p->log_likelihood;
  }
  forward_backward(m, x, T, p);
  fit->log_likelihood = p->log_likelihood;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_baum_welch_gaussian(const double* x, size_t n,
                                                          const datamunge_algorithms_GaussianHmm* initial,
                                                          const datamunge_algorithms_GaussianHmmOptions* options,
                                                          datamunge_algorithms_GaussianHmmFit* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check_model(initial));
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "baum_welch_gaussian: need at least two observations");
  const datamunge_algorithms_GaussianHmmOptions o =
      options ? *options : datamunge_algorithms_GaussianHmmOptions_default();
  const size_t K = initial->states, T = n;
  datamunge_algorithms_GaussianHmmFit fit;
  memset(&fit, 0, sizeof fit);
  DATAMUNGE_TRY(model_alloc(K, &fit.model));
  memcpy(fit.model.initial, initial->initial, K * sizeof(double));
  memcpy(fit.model.transition, initial->transition, K * K * sizeof(double));
  memcpy(fit.model.mean, initial->mean, K * sizeof(double));
  memcpy(fit.model.sd, initial->sd, K * sizeof(double));
  fit.parameters = o.independent ? (K - 1) + 2 * K : (K - 1) + K * (K - 1) + 2 * K;
  pass p;
  datamunge_status st = pass_alloc(&p, T, K);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GaussianHmmFit_free(&fit);
    return st;
  }
  /* gamma (T x K), xi_sum and xi (K x K), occupancy and occupancy_all (K) */
  double* work = NULL;
  if (T > ((size_t)-1 / sizeof(double) - 2 * K * K - 2 * K) / K) st = oom();
  else if (!(work = (double*)datamunge_alloc((T * K + 2 * K * K + 2 * K) * sizeof(double)))) st = oom();
  if (st == DATAMUNGE_OK)
    st = em(x, T, &o, &fit, &p, work, work + T * K, work + T * K + K * K, work + T * K + 2 * K * K,
            work + T * K + 2 * K * K + K);
  datamunge_free(work);
  pass_free(&p);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GaussianHmmFit_free(&fit);
    return st;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

static double lg(double v) { return v > 0 ? log(v) : -INFINITY; }

datamunge_status datamunge_algorithms_gaussian_hmm_viterbi(const datamunge_algorithms_GaussianHmm* model,
                                                           const double* x, size_t n, size_t* out) {
  DATAMUNGE_TRY(check_model(model));
  const size_t K = model->states, T = n;
  if (T == 0) return DATAMUNGE_OK;
  if (T > (size_t)-1 / sizeof(double) / K) return oom();
  double* delta = (double*)datamunge_alloc(T * K * sizeof(double));
  size_t* back = (size_t*)datamunge_calloc(T * K, sizeof(size_t));
  if (!delta || !back) {
    datamunge_free(delta);
    datamunge_free(back);
    return oom();
  }
  for (size_t i = 0; i < K; ++i)
    delta[i] = lg(model->initial[i]) + log(dmax(normal_pdf(x[0], model->mean[i], model->sd[i]), 1e-300));
  for (size_t t = 1; t < T; ++t)
    for (size_t j = 0; j < K; ++j) {
      double best = -INFINITY;
      for (size_t i = 0; i < K; ++i) {
        const double v = delta[(t - 1) * K + i] + lg(model->transition[i * K + j]);
        if (v > best) {
          best = v;
          back[t * K + j] = i;
        }
      }
      delta[t * K + j] = best + log(dmax(normal_pdf(x[t], model->mean[j], model->sd[j]), 1e-300));
    }
  /* first maximal element under operator< (std::max_element) */
  size_t arg = 0;
  for (size_t i = 1; i < K; ++i)
    if (delta[(T - 1) * K + arg] < delta[(T - 1) * K + i]) arg = i;
  out[T - 1] = arg;
  for (size_t t = T - 1; t > 0; --t) out[t - 1] = back[t * K + out[t]];
  datamunge_free(delta);
  datamunge_free(back);
  return DATAMUNGE_OK;
}

/* Cumulative-weight roulette; fewer than two weights give 0 without a draw. */
static datamunge_status draw(datamunge_random_Source* rng, const double* w, size_t size, size_t* out) {
  *out = 0;
  if (size < 2) return DATAMUNGE_OK;
  double total = 0.0, u = 0.0, acc = 0.0;
  for (size_t i = 0; i < size; ++i) total += w[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (size_t i = 0; i < size; ++i) {
    acc += w[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sample_hmm(const datamunge_algorithms_HiddenMarkovModel* model, size_t T,
                                                 uint64_t seed, datamunge_algorithms_HmmSample* out) {
  memset(out, 0, sizeof *out);
  if (T == 0) return DATAMUNGE_OK;
  if (T > (size_t)-1 / sizeof(size_t)) return oom();
  datamunge_algorithms_HmmSample s;
  s.states = (size_t*)datamunge_alloc(T * sizeof(size_t));
  s.observations = (size_t*)datamunge_alloc(T * sizeof(size_t));
  s.size = T;
  if (!s.states || !s.observations) {
    datamunge_algorithms_HmmSample_free(&s);
    return oom();
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  size_t q = 0;
  datamunge_status st = draw(&rng, model->initial, model->states, &q);
  for (size_t t = 0; t < T && st == DATAMUNGE_OK; ++t) {
    if (t > 0) {
      if (q >= model->transition_rows) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample_hmm: state has no transition or emission row");
        break;
      }
      st = draw(&rng, model->transition[q], model->transition_widths[q], &q);
      if (st != DATAMUNGE_OK) break;
    }
    s.states[t] = q;
    if (q >= model->emission_rows) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample_hmm: state has no transition or emission row");
      break;
    }
    st = draw(&rng, model->emission[q], model->emission_widths[q], &s.observations[t]);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HmmSample_free(&s);
    return st;
  }
  *out = s;
  return DATAMUNGE_OK;
}
