/** @file nested_sampling.c
 *  @brief Finite-walk nested sampling with complete guards and corrected mass accounting.
 */
#include <datamunge/algorithms/nested_sampling.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_NestedSamplingResult ns_result;
typedef datamunge_algorithms_NestedSamplingTrace ns_trace;

static datamunge_status ns_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nested sampling: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status ns_mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nested sampling: geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Grows a library array to hold @p need elements of @p size bytes. */
static datamunge_status ns_reserve(void** p, size_t* cap, size_t need, size_t size) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 8;
  while (nc < need) nc *= 2;
  void* q = datamunge_realloc(*p, nc * size);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  *p = q;
  *cap = nc;
  return DATAMUNGE_OK;
}

static double ns_logaddexp(double a, double b) {
  if (a == -INFINITY) return b;
  if (b == -INFINITY) return a;
  return (a < b ? b : a) + log1p(exp(-fabs(a - b)));
}

static datamunge_status ns_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

/** @brief Run state. */
typedef struct ns_run_state {
  datamunge_algorithms_NestedLogLikelihood f;
  void* user;
  size_t d;
  ns_trace* out;
  size_t max_entries;
  /* retained quadrature points */
  ns_result* result;
  size_t sample_cap;
  double* values;
  double* prior_log_weights;
  size_t values_cap, weights_cap;
  double likelihood_offset, relative_log_evidence, logZ;
  /* trace capacities */
  size_t prop_cap, prop_pt_cap, iter_cap, iter_vec_cap;
} ns_run_state;

static datamunge_status ns_admit(ns_run_state* s, size_t n) {
  if (!s->out) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(ns_add(s->out->captured_entries, n, &next));
  if (s->max_entries && next > s->max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nested sampling: capture quota");
  s->out->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status ns_evaluate(ns_run_state* s, const double* p, double* v) {
  double value = 0;
  DATAMUNGE_TRY(s->f(p, s->d, s->user, &value));
  if (s->out) DATAMUNGE_TRY(ns_add(s->out->likelihood_calls, 1, &s->out->likelihood_calls));
  if (isnan(value) || value == INFINITY)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "nested sampling: callback must return finite or -infinity");
  *v = value;
  return DATAMUNGE_OK;
}

static datamunge_status ns_retain(ns_run_state* s, const double* p, double ll, double log_prior_weight) {
  size_t units = 0;
  DATAMUNGE_TRY(ns_add(2, s->d, &units));
  DATAMUNGE_TRY(ns_admit(s, units));
  ns_result* r = s->result;
  const size_t k = r->sample_count;
  DATAMUNGE_TRY(ns_reserve((void**)&r->samples, &s->sample_cap, (k + 1) * s->d, sizeof(double)));
  DATAMUNGE_TRY(ns_reserve((void**)&s->values, &s->values_cap, k + 1, sizeof(double)));
  DATAMUNGE_TRY(ns_reserve((void**)&s->prior_log_weights, &s->weights_cap, k + 1, sizeof(double)));
  memcpy(r->samples + k * s->d, p, s->d * sizeof(double));
  s->values[k] = ll;
  s->prior_log_weights[k] = log_prior_weight;
  r->sample_count = k + 1;
  if (ll != -INFINITY) {
    if (ll > s->likelihood_offset) {
      s->relative_log_evidence += s->likelihood_offset - ll;
      s->likelihood_offset = ll;
    }
    s->relative_log_evidence =
        ns_logaddexp(s->relative_log_evidence, log_prior_weight + (ll - s->likelihood_offset));
    s->logZ = s->likelihood_offset + s->relative_log_evidence;
    if (!isfinite(s->logZ)) return datamunge_error(DATAMUNGE_OVERFLOW, "nested sampling: log evidence overflow");
  }
  return DATAMUNGE_OK;
}

static datamunge_status ns_body(ns_run_state* s, const double* lo, const double* hi, size_t num_live,
                                size_t max_iterations, uint64_t seed, size_t walk_steps, double remaining_fraction,
                                double* width, double** live, double** live_logl, double** step, double** cur) {
  const size_t d = s->d;
  ns_trace* out = s->out;
  ns_result* result = s->result;
  size_t units = 0, tmp = 0;
  if (out) {
    DATAMUNGE_TRY(ns_mul(2, d, &tmp));
    DATAMUNGE_TRY(ns_add(tmp, 6, &units));
    DATAMUNGE_TRY(ns_admit(s, units));
  }
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(ns_mt_next, &mt);
  *live = (double*)datamunge_alloc(num_live * d * sizeof(double));
  *live_logl = (double*)datamunge_alloc(num_live * sizeof(double));
  *step = (double*)datamunge_alloc(d * sizeof(double));
  *cur = (double*)datamunge_alloc(2 * d * sizeof(double));
  if (!*live || !*live_logl || !*step || !*cur)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  double *L = *live, *LL = *live_logl, *st = *step, *cu = *cur, *proposal = *cur + d;
  for (size_t k = 0; k < d; ++k) st[k] = .1 * width[k];
  if (out) {
    out->initial_points = (double*)datamunge_alloc(num_live * d * sizeof(double));
    out->initial_log_likelihood = (double*)datamunge_alloc(num_live * sizeof(double));
    if (!out->initial_points || !out->initial_log_likelihood)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  }
  DATAMUNGE_TRY(ns_add(1, d, &units));
  for (size_t i = 0; i < num_live; ++i) {
    DATAMUNGE_TRY(ns_admit(s, units));
    for (size_t k = 0; k < d; ++k) {
      double u;
      DATAMUNGE_TRY(datamunge_random_uniform01(&src, &u));
      L[i * d + k] = lo[k] + u * width[k];
      if (!isfinite(L[i * d + k])) return datamunge_error(DATAMUNGE_OVERFLOW, "nested sampling: prior draw overflow");
    }
    DATAMUNGE_TRY(ns_evaluate(s, L + i * d, &LL[i]));
    if (out) {
      memcpy(out->initial_points + i * d, L + i * d, d * sizeof(double));
      out->initial_log_likelihood[i] = LL[i];
      out->initial_count = i + 1;
    }
  }
  const double invN = 1. / (double)num_live, logN = log((double)num_live), shell_offset = log(-expm1(-invN));
  double logX = 0;
  size_t iter_units = 0;
  DATAMUNGE_TRY(ns_mul(4, d, &tmp));
  DATAMUNGE_TRY(ns_add(1, tmp, &iter_units));
  for (size_t iter = 0; iter < max_iterations; ++iter) {
    DATAMUNGE_TRY(ns_admit(s, iter_units));
    datamunge_algorithms_NestedSamplingIteration rec;
    memset(&rec, 0, sizeof rec);
    size_t worst = 0;
    for (size_t i = 1; i < num_live; ++i)
      if (LL[i] < LL[worst]) worst = i;
    rec.worst = worst;
    rec.threshold = LL[worst];
    rec.log_mass_before = logX;
    rec.log_shell = logX + shell_offset;
    rec.log_weight = rec.log_shell + rec.threshold;
    double* vecs = NULL;
    if (out) {
      DATAMUNGE_TRY(ns_reserve((void**)&out->iterations, &s->iter_cap, out->iteration_count + 1, sizeof rec));
      DATAMUNGE_TRY(ns_reserve((void**)&out->iteration_vectors, &s->iter_vec_cap, (out->iteration_count + 1) * 4 * d,
                               sizeof(double)));
      vecs = out->iteration_vectors + out->iteration_count * 4 * d;
      memcpy(vecs, L + worst * d, d * sizeof(double));
      memcpy(vecs + 2 * d, st, d * sizeof(double));
    }
    DATAMUNGE_TRY(ns_retain(s, L + worst * d, rec.threshold, rec.log_shell));
    rec.log_evidence_dead = s->logZ;
    size_t survivor = worst;
    while (survivor == worst) {
      double u;
      DATAMUNGE_TRY(datamunge_random_uniform01(&src, &u));
      survivor = (size_t)(u * (double)num_live);
      if (survivor >= num_live) survivor = num_live - 1;
    }
    rec.survivor = survivor;
    memcpy(cu, L + survivor * d, d * sizeof(double));
    double cur_logl = LL[survivor];
    for (size_t sidx = 0; sidx < walk_steps; ++sidx) {
      DATAMUNGE_TRY(ns_admit(s, units));
      datamunge_algorithms_NestedSamplingProposal p;
      memset(&p, 0, sizeof p);
      p.iteration = iter;
      p.step = sidx;
      p.in_box = true;
      for (size_t k = 0; k < d; ++k) {
        double g;
        DATAMUNGE_TRY(datamunge_random_normal(&src, &g));
        proposal[k] = cu[k] + st[k] * g;
        if (!isfinite(proposal[k]) || proposal[k] < lo[k] || proposal[k] > hi[k]) p.in_box = false;
      }
      if (p.in_box) {
        p.evaluated = true;
        DATAMUNGE_TRY(ns_evaluate(s, proposal, &p.log_likelihood));
        p.accepted = p.log_likelihood > rec.threshold;
        if (p.accepted) {
          memcpy(cu, proposal, d * sizeof(double));
          cur_logl = p.log_likelihood;
          ++rec.accepts;
        }
      }
      if (out) {
        DATAMUNGE_TRY(ns_reserve((void**)&out->proposals, &s->prop_cap, out->proposal_count + 1, sizeof p));
        DATAMUNGE_TRY(ns_reserve((void**)&out->proposal_points, &s->prop_pt_cap, (out->proposal_count + 1) * d,
                                 sizeof(double)));
        out->proposals[out->proposal_count] = p;
        memcpy(out->proposal_points + out->proposal_count * d, proposal, d * sizeof(double));
        ++out->proposal_count;
      }
    }
    const double factor = (double)rec.accepts / (double)walk_steps > .5 ? 1.1 : .9;
    for (size_t k = 0; k < d; ++k) {
      st[k] *= factor;
      if (!isfinite(st[k]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "nested sampling: adaptive proposal scale overflow");
    }
    memcpy(L + worst * d, cu, d * sizeof(double));
    LL[worst] = cur_logl;
    result->iterations = iter + 1;
    logX = -(double)result->iterations / (double)num_live;
    rec.log_mass_after = logX;
    rec.replacement_log_likelihood = cur_logl;
    rec.strict_replacement = cur_logl > rec.threshold;
    double max_ll = LL[0];
    for (size_t i = 1; i < num_live; ++i)
      if (max_ll < LL[i]) max_ll = LL[i];
    rec.log_remaining_estimate = max_ll + logX;
    const double remaining_ratio = (max_ll - s->likelihood_offset) + logX - s->relative_log_evidence;
    rec.stop = remaining_fraction > 0 && isfinite(s->logZ) && remaining_ratio < log(remaining_fraction);
    if (out) {
      memcpy(vecs + d, cu, d * sizeof(double));
      memcpy(vecs + 3 * d, st, d * sizeof(double));
      out->iterations[out->iteration_count++] = rec;
      if (rec.stop) out->heuristic_stopped = true;
    }
    if (rec.stop) break;
  }
  if (out) {
    out->final_live = (datamunge_algorithms_NestedSamplingFinal*)datamunge_alloc(
        num_live * sizeof(datamunge_algorithms_NestedSamplingFinal));
    out->final_points = (double*)datamunge_alloc(num_live * d * sizeof(double));
    if (!out->final_live || !out->final_points)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  }
  for (size_t i = 0; i < num_live; ++i) {
    DATAMUNGE_TRY(ns_admit(s, units));
    const double lp = logX - logN, lw = lp + LL[i];
    if (out) {
      out->final_live[i].log_likelihood = LL[i];
      out->final_live[i].log_prior_weight = lp;
      out->final_live[i].log_weight = lw;
      memcpy(out->final_points + i * d, L + i * d, d * sizeof(double));
      out->final_count = i + 1;
    }
    DATAMUNGE_TRY(ns_retain(s, L + i * d, LL[i], lp));
  }
  result->log_evidence = s->logZ;
  const bool zero = s->logZ == -INFINITY;
  if (out) out->zero_evidence = zero;
  result->log_weights = (double*)datamunge_alloc((result->sample_count ? result->sample_count : 1) * sizeof(double));
  if (!result->log_weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  long double information = 0;
  for (size_t i = 0; i < result->sample_count; ++i) {
    const double normalized =
        zero ? -INFINITY : s->prior_log_weights[i] + (s->values[i] - s->likelihood_offset) - s->relative_log_evidence;
    result->log_weights[i] = normalized;
    if (isfinite(normalized))
      information += expl((long double)normalized) *
                     (((long double)s->values[i] - s->likelihood_offset) - s->relative_log_evidence);
  }
  if (!isfinite(information) || fabsl(information) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "nested sampling: information overflow");
  if (out) out->raw_information = (double)information;
  const double info = (double)information;
  result->information = 0. < info ? info : 0.;
  result->log_evidence_error = sqrt(result->information / (double)num_live);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_NestedSamplingResult_free(ns_result* r) {
  if (!r) return;
  datamunge_free(r->samples);
  datamunge_free(r->log_weights);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_NestedSamplingTrace_free(ns_trace* t) {
  if (!t) return;
  datamunge_algorithms_NestedSamplingResult_free(&t->result);
  datamunge_free(t->initial_points);
  datamunge_free(t->initial_log_likelihood);
  datamunge_free(t->proposals);
  datamunge_free(t->proposal_points);
  datamunge_free(t->iterations);
  datamunge_free(t->iteration_vectors);
  datamunge_free(t->final_live);
  datamunge_free(t->final_points);
  memset(t, 0, sizeof *t);
}

static datamunge_status ns_run(datamunge_algorithms_NestedLogLikelihood f, void* user, const double* lo,
                               const double* hi, size_t d, size_t num_live, size_t max_iterations, uint64_t seed,
                               size_t walk_steps, size_t max_entries, double remaining_fraction, ns_trace* out,
                               ns_result* result) {
  if (!f || !d || num_live < 2 || !walk_steps || !isfinite(remaining_fraction) || remaining_fraction < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested sampling: invalid complete controls");
  double* width = (double*)datamunge_alloc(d * sizeof(double));
  if (!width) return datamunge_error(DATAMUNGE_NO_MEMORY, "nested sampling: out of memory");
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < d; ++k) {
    width[k] = hi[k] - lo[k];
    if (!isfinite(lo[k]) || !isfinite(hi[k]) || !isfinite(width[k]) || width[k] <= 0) {
      datamunge_free(width);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested sampling: finite positive widths required");
    }
  }
  size_t count = 0, tmp = 0;
  if ((st = ns_add(num_live, max_iterations, &count)) != DATAMUNGE_OK ||
      (st = ns_mul(count, d, &tmp)) != DATAMUNGE_OK || (st = ns_mul(max_iterations, walk_steps, &tmp)) != DATAMUNGE_OK) {
    datamunge_free(width);
    return st;
  }
  /* the C++ original bounded these by vector<vector<double>>::max_size() and vector<double>::max_size() */
  if (count > (size_t)PTRDIFF_MAX / 24 || num_live > (size_t)PTRDIFF_MAX / sizeof(double)) {
    datamunge_free(width);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nested sampling: vector geometry");
  }
  ns_run_state s;
  memset(&s, 0, sizeof s);
  s.f = f;
  s.user = user;
  s.d = d;
  s.out = out;
  s.max_entries = max_entries;
  s.result = result;
  s.likelihood_offset = -INFINITY;
  s.relative_log_evidence = -INFINITY;
  s.logZ = -INFINITY;
  result->log_evidence = -INFINITY;
  result->dim = d;
  double *live = NULL, *live_logl = NULL, *step = NULL, *cur = NULL;
  st = ns_body(&s, lo, hi, num_live, max_iterations, seed, walk_steps, remaining_fraction, width, &live, &live_logl,
               &step, &cur);
  datamunge_free(width);
  datamunge_free(live);
  datamunge_free(live_logl);
  datamunge_free(step);
  datamunge_free(cur);
  datamunge_free(s.values);
  datamunge_free(s.prior_log_weights);
  return st;
}

datamunge_status datamunge_algorithms_nested_sampling(datamunge_algorithms_NestedLogLikelihood f, void* user,
                                                      const double* lo, const double* hi, size_t dim, size_t num_live,
                                                      size_t max_iterations, uint64_t seed, size_t walk_steps,
                                                      double remaining_fraction, ns_result* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st =
      ns_run(f, user, lo, hi, dim, num_live, max_iterations, seed, walk_steps, 0, remaining_fraction, NULL, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NestedSamplingResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_nested_sampling_trace(datamunge_algorithms_NestedLogLikelihood f, void* user,
                                                            const double* lo, const double* hi, size_t dim,
                                                            size_t num_live, size_t max_iterations, uint64_t seed,
                                                            size_t walk_steps, size_t max_trace_entries,
                                                            double remaining_fraction, ns_trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = ns_run(f, user, lo, hi, dim, num_live, max_iterations, seed, walk_steps, max_trace_entries,
                               remaining_fraction, out, &out->result);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NestedSamplingTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_nested_sampling_demo_log_likelihood(const double* p, size_t size, double* out) {
  if (size != 2 || !isfinite(p[0]) || !isfinite(p[1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested Gaussian: two finite coordinates required");
  const double x = p[0] - 2., y = p[1] + 1.;
  *out = -.5 * (x * x + y * y);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_nested_sampling_demo_log_evidence(void) {
  static const double mus[2] = {2., -1.};
  double z = 1;
  for (int i = 0; i < 2; ++i) {
    const double mu = mus[i];
    z *= sqrt(3.141592653589793 / 2.) * (erf((10. - mu) / sqrt(2.)) - erf((-10. - mu) / sqrt(2.))) / 20.;
  }
  return log(z);
}
