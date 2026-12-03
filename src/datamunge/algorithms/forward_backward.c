/** @file forward_backward.c
 *  @brief Checked scaled forward-backward recursion and widened path enumeration.
 */
#include <datamunge/algorithms/forward_backward.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_HiddenMarkovModel hmm_model;

static datamunge_status hmm_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMM count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status hmm_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMM count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status hmm_nonfinite(void) { return datamunge_error(DATAMUNGE_OVERFLOW, "HMM nonfinite arithmetic"); }
static datamunge_status hmm_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "HMM: out of memory"); }

#define HMM_FINITE(x)                     \
  do {                                    \
    if (!isfinite(x)) return hmm_nonfinite(); \
  } while (0)

static datamunge_status hmm_distribution(const double* row, size_t width) {
  long double sum = 0;
  for (size_t i = 0; i < width; ++i) {
    const double x = row[i];
    if (!isfinite(x) || x < 0 || x > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM probability outside finite [0,1]");
    sum += (long double)x;
  }
  if (!isfinite(sum) || fabsl(sum - 1.L) > 1e-12L)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM distribution must sum to1");
  return DATAMUNGE_OK;
}

static size_t hmm_symbols(const hmm_model* h) { return h->emission_rows ? h->emission_widths[0] : 0; }

datamunge_status datamunge_algorithms_hmm_validate(const hmm_model* h, const size_t* obs, size_t count) {
  const size_t n = h->states, m = hmm_symbols(h);
  if (h->transition_rows != n || h->emission_rows != n || (n && m == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM invalid model shape");
  for (size_t i = 0; i < n; ++i)
    if (h->transition_widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM transition must be square");
  for (size_t i = 0; i < n; ++i)
    if (h->emission_widths[i] != m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM emissions must be rectangular");
  if (n) {
    DATAMUNGE_TRY(hmm_distribution(h->initial, n));
    for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(hmm_distribution(h->transition[i], n));
    for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(hmm_distribution(h->emission[i], m));
  }
  for (size_t t = 0; t < count; ++t)
    if (obs[t] >= m) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "hmm: observation symbol out of range");
  return DATAMUNGE_OK;
}

/** @brief Boolean support probe after a zero predictive mass; *out tells whether a positive prefix path exists. */
static datamunge_status hmm_supported(const hmm_model* h, const size_t* obs, size_t length,
                                      datamunge_algorithms_ForwardBackwardWork* w, bool* out) {
  const size_t n = h->states;
  bool* a = (bool*)datamunge_alloc(n * sizeof(bool));
  bool* b = (bool*)datamunge_alloc(n * sizeof(bool));
  if (!a || !b) {
    datamunge_free(a);
    datamunge_free(b);
    return hmm_oom();
  }
  for (size_t i = 0; i < n; ++i) {
    a[i] = h->initial[i] > 0 && h->emission[i][obs[0]] > 0;
    ++w->support_initial_tests;
  }
  for (size_t t = 1; t < length; ++t) {
    for (size_t j = 0; j < n; ++j) b[j] = false;
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i) {
        b[j] = b[j] || (a[i] && h->transition[i][j] > 0 && h->emission[j][obs[t]] > 0);
        ++w->support_pair_visits;
      }
    bool* swap = a;
    a = b;
    b = swap;
  }
  bool any = false;
  for (size_t i = 0; i < n; ++i) any = any || a[i];
  datamunge_free(a);
  datamunge_free(b);
  *out = any;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ForwardBackwardResult_free(datamunge_algorithms_ForwardBackwardResult* r) {
  if (!r) return;
  datamunge_free(r->alpha);
  datamunge_free(r->beta);
  datamunge_free(r->gamma);
  datamunge_free(r->scale);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_HmmPathEnumeration_free(datamunge_algorithms_HmmPathEnumeration* e) {
  if (!e) return;
  datamunge_free(e->gamma);
  datamunge_free(e->best_states);
  memset(e, 0, sizeof *e);
}

datamunge_status datamunge_algorithms_forward_backward_entries(size_t n, size_t t, size_t* out) {
  if (!n || !t) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) || t > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) ||
      t > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMM result capacity");
  size_t tn = 0, a = 0, b = 0;
  DATAMUNGE_TRY(hmm_mul(t, n, &tn));
  DATAMUNGE_TRY(hmm_mul(3, tn, &b));
  DATAMUNGE_TRY(hmm_mul(4, t, &a));
  return hmm_add(a, b, out);
}

/* The kernel below; on any failure the caller frees the partial result. */
static datamunge_status hmm_run(const hmm_model* h, const size_t* obs, size_t t,
                                datamunge_algorithms_ForwardBackwardResult* r,
                                datamunge_algorithms_ForwardBackwardWork* w) {
  const size_t n = h->states;
  bool impossible = false;
  double* const alpha = r->alpha;
  double* const beta = r->beta;
  double* const gamma = r->gamma;
  double* const scale = r->scale;
#define AL(s, i) alpha[(s) * n + (i)]
#define BE(s, i) beta[(s) * n + (i)]
#define GA(s, i) gamma[(s) * n + (i)]
  double sum0 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    AL(0, i) = h->initial[i] * h->emission[i][obs[0]];
    HMM_FINITE(AL(0, i));
    sum0 += AL(0, i);
    HMM_FINITE(sum0);
    ++w->initial_products;
  }
  if (sum0 == 0) {
    bool sup = false;
    DATAMUNGE_TRY(hmm_supported(h, obs, 1, w, &sup));
    if (!sup) impossible = true;
    else
      return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "forward backward positive initial mass underflow");
  }
  scale[0] = sum0 > 0.0 ? 1.0 / sum0 : 0.0;
  HMM_FINITE(scale[0]);
  for (size_t i = 0; i < n; ++i) {
    AL(0, i) *= scale[0];
    HMM_FINITE(AL(0, i));
    ++w->forward_scalings;
  }
  ++w->completed_forward_steps;

  for (size_t step = 1; step < t; ++step) {
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (size_t i = 0; i < n; ++i) {
        acc += AL(step - 1, i) * h->transition[i][j];
        HMM_FINITE(acc);
        ++w->forward_transition_terms;
      }
      AL(step, j) = acc * h->emission[j][obs[step]];
      HMM_FINITE(AL(step, j));
      sum += AL(step, j);
      HMM_FINITE(sum);
      ++w->forward_emission_products;
    }
    if (sum == 0 && !impossible) {
      bool sup = false;
      DATAMUNGE_TRY(hmm_supported(h, obs, step + 1, w, &sup));
      if (sup) return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "forward backward positive predictive mass underflow");
      impossible = true;
    }
    scale[step] = sum > 0.0 ? 1.0 / sum : 0.0;
    HMM_FINITE(scale[step]);
    for (size_t j = 0; j < n; ++j) {
      AL(step, j) *= scale[step];
      HMM_FINITE(AL(step, j));
      ++w->forward_scalings;
    }
    ++w->completed_forward_steps;
  }

  for (size_t i = 0; i < n; ++i) {
    BE(t - 1, i) = scale[t - 1];
    ++w->backward_initializations;
  }
  for (size_t step = t - 1; step > 0; --step)
    for (size_t i = 0; i < n; ++i) {
      double acc = 0.0;
      for (size_t j = 0; j < n; ++j) {
        acc += h->transition[i][j] * h->emission[j][obs[step]] * BE(step, j);
        HMM_FINITE(acc);
        ++w->backward_transition_terms;
      }
      BE(step - 1, i) = acc * scale[step - 1];
      HMM_FINITE(BE(step - 1, i));
      ++w->backward_scalings;
    }

  for (size_t step = 0; step < t; ++step) {
    double norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
      GA(step, i) = AL(step, i) * BE(step, i);
      HMM_FINITE(GA(step, i));
      norm += GA(step, i);
      HMM_FINITE(norm);
      ++w->posterior_products;
    }
    if (norm > 0.0)
      for (size_t i = 0; i < n; ++i) {
        GA(step, i) /= norm;
        HMM_FINITE(GA(step, i));
        ++w->posterior_divisions;
      }
    else if (!impossible)
      return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "forward backward positive posterior norm underflow");
  }

  for (size_t step = 0; step < t; ++step) {
    r->log_likelihood -= (scale[step] > 0.0 ? log(scale[step]) : 0.0);
    HMM_FINITE(r->log_likelihood);
    w->scale_logs += scale[step] > 0;
  }
  if (impossible) r->log_likelihood = -(double)INFINITY;
#undef AL
#undef BE
#undef GA
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_forward_backward_work(const hmm_model* h, const size_t* obs, size_t t,
                                                            size_t cap, datamunge_algorithms_ForwardBackwardResult* result,
                                                            datamunge_algorithms_ForwardBackwardWork* work) {
  DATAMUNGE_TRY(datamunge_algorithms_hmm_validate(h, obs, t));
  const size_t n = h->states;
  datamunge_algorithms_ForwardBackwardResult r;
  datamunge_algorithms_ForwardBackwardWork w;
  memset(&r, 0, sizeof r);
  memset(&w, 0, sizeof w);
  w.states = n;
  w.symbols = hmm_symbols(h);
  w.observations = t;
  size_t entries = 0, scratch = 0;
  DATAMUNGE_TRY(datamunge_algorithms_forward_backward_entries(n, t, &entries));
  if (cap && entries > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "forward backward whole result cap");
  if (n && t) {
    DATAMUNGE_TRY(hmm_mul(t - 1, n, &scratch));
    DATAMUNGE_TRY(hmm_mul(scratch, n, &scratch));
    DATAMUNGE_TRY(hmm_mul(t, n, &scratch));
  }
  if (t && n) {
    const size_t cells = t * n;
    r.rows = t;
    r.cols = n;
    r.alpha = (double*)datamunge_calloc(cells, sizeof(double));
    r.beta = (double*)datamunge_calloc(cells, sizeof(double));
    r.gamma = (double*)datamunge_calloc(cells, sizeof(double));
    r.scale = (double*)datamunge_calloc(t, sizeof(double));
    datamunge_status st = (!r.alpha || !r.beta || !r.gamma || !r.scale) ? hmm_oom() : hmm_run(h, obs, t, &r, &w);
    if (st != DATAMUNGE_OK) {
      datamunge_algorithms_ForwardBackwardResult_free(&r);
      return st;
    }
  }
  *result = r;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmm_enumeration_paths(size_t n, size_t t, size_t* out) {
  if (!t) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  if (n < 2) {
    *out = n;
    return DATAMUNGE_OK;
  }
  size_t count = 1;
  for (size_t i = 0; i < t; ++i) DATAMUNGE_TRY(hmm_mul(count, n, &count));
  *out = count;
  return DATAMUNGE_OK;
}

static datamunge_status hmm_product(long double a, double b, long double* out) {
  const long double p = a * (long double)b;
  HMM_FINITE(p);
  if (a > 0 && b > 0 && p == 0)
    return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "HMM widened positive joint product underflow");
  *out = p;
  return DATAMUNGE_OK;
}

static datamunge_status hmm_joint(const hmm_model* h, const size_t* obs, size_t t, const size_t* q, long double* out) {
  if (!t) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  long double p = 0;
  DATAMUNGE_TRY(hmm_product(h->initial[q[0]], h->emission[q[0]][obs[0]], &p));
  for (size_t s = 1; s < t; ++s) {
    DATAMUNGE_TRY(hmm_product(p, h->transition[q[s - 1]][q[s]], &p));
    DATAMUNGE_TRY(hmm_product(p, h->emission[q[s]][obs[s]], &p));
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmm_path_probability(const hmm_model* h, const size_t* obs, size_t t,
                                                           const size_t* q, size_t q_count, long double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_hmm_validate(h, obs, t));
  if (q_count != t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HMM path length differs from observation length");
  for (size_t i = 0; i < q_count; ++i)
    if (q[i] >= h->states) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "HMM state ID out of range");
  return hmm_joint(h, obs, t, q, out);
}

static datamunge_status hmm_enumerate(const hmm_model* h, const size_t* obs, size_t t, size_t paths, size_t* q,
                                      datamunge_algorithms_HmmPathEnumeration* r) {
  const size_t n = h->states;
  for (size_t code = 0; code < paths; ++code) {
    size_t digits = code;
    for (size_t step = 0; step < t; ++step) {
      q[step] = digits % n;
      digits /= n;
    }
    long double p = 0;
    DATAMUNGE_TRY(hmm_joint(h, obs, t, q, &p));
    r->probability += p;
    HMM_FINITE(r->probability);
    if (p > r->best_probability) {
      r->best_probability = p;
      if (t) memcpy(r->best_states, q, t * sizeof *q);
      r->best_count = t;
    }
    for (size_t step = 0; step < t; ++step) {
      long double* g = &r->gamma[step * n + q[step]];
      *g += p;
      HMM_FINITE(*g);
    }
    ++r->paths;
  }
  if (r->probability > 0) {
    r->log_likelihood = logl(r->probability);
    HMM_FINITE(r->log_likelihood);
    for (size_t i = 0; i < t * n; ++i) r->gamma[i] /= r->probability;
  } else
    r->log_likelihood = -(long double)INFINITY;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmm_enumerate_paths(const hmm_model* h, const size_t* obs, size_t t, size_t cap,
                                                          datamunge_algorithms_HmmPathEnumeration* out) {
  DATAMUNGE_TRY(datamunge_algorithms_hmm_validate(h, obs, t));
  const size_t n = h->states;
  size_t paths = 0, scratch = 0;
  DATAMUNGE_TRY(datamunge_algorithms_hmm_enumeration_paths(n, t, &paths));
  DATAMUNGE_TRY(hmm_mul(t, paths, &scratch));
  DATAMUNGE_TRY(hmm_mul(t, n, &scratch));
  if (n > (size_t)PTRDIFF_MAX / sizeof(long double) || t > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) ||
      t > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMM enumeration capacity");
  if (cap && paths > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMM enumeration path cap");
  datamunge_algorithms_HmmPathEnumeration r;
  memset(&r, 0, sizeof r);
  r.rows = t;
  r.cols = n;
  r.gamma = (long double*)datamunge_calloc((t * n) != 0 ? t * n : 1, sizeof(long double));
  r.best_states = (size_t*)datamunge_alloc(t ? t * sizeof(size_t) : 1);
  size_t* q = (size_t*)datamunge_alloc(t ? t * sizeof(size_t) : 1);
  datamunge_status st = (!r.gamma || !r.best_states || !q) ? hmm_oom() : hmm_enumerate(h, obs, t, paths, q, &r);
  datamunge_free(q);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HmmPathEnumeration_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_forward_backward_example_model(double* initial, double* transition, double* emission) {
  static const double pi[2] = {.6, .4}, a[4] = {.7, .3, .4, .6}, b[6] = {.5, .4, .1, .1, .3, .6};
  memcpy(initial, pi, sizeof pi);
  memcpy(transition, a, sizeof a);
  memcpy(emission, b, sizeof b);
}

void datamunge_algorithms_forward_backward_example_observations(size_t* out) {
  static const size_t o[DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_OBSERVATIONS] = {0, 0, 1, 2, 2, 2, 1, 0, 1, 2, 2, 1, 0, 0};
  memcpy(out, o, sizeof o);
}
