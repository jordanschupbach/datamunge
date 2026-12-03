/** @file nuts.c
 *  @brief Recursive NUTS tree building and the sampling loop (see nuts.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/detail/dual_averaging.h>
#include <datamunge/bayes/detail/leapfrog.h>
#include <datamunge/bayes/nuts.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

datamunge_bayes_NUTSOptions datamunge_bayes_NUTSOptions_default(void) {
  datamunge_bayes_NUTSOptions o = {1000, 1000, 10, 0.1, 0.8, 1000.0, 42};
  return o;
}

void datamunge_bayes_NUTSResult_free(datamunge_bayes_NUTSResult* r) {
  if (!r) return;
  datamunge_free(r->samples);
  datamunge_free(r->divergent);
  datamunge_free(r->tree_depth);
  datamunge_free(r->n_leapfrog);
  datamunge_free(r->energy);
  datamunge_free(r->accept_stat);
  datamunge_free(r->warmup_samples);
  datamunge_free(r->warmup_step_size);
  datamunge_free(r->warmup_accept_stat);
  datamunge_free(r->warmup_tree_depth);
  memset(r, 0, sizeof *r);
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Shared sampler context. */
typedef struct Ctx {
  const datamunge_optim_DifferentiableFunction* f; /**< Log posterior. */
  size_t d;                                        /**< Dimension. */
  datamunge_random_Source* rng;                    /**< Uniform source. */
  double log_u;                                    /**< Log slice level. */
  double step_size;                                /**< Current step size. */
  double h0;                                       /**< Initial Hamiltonian. */
  double max_delta_error;                          /**< Divergence threshold. */
} Ctx;

/** @brief A subtree: buffer holds minus q, minus p, plus q, plus p and proposal (d values each). */
typedef struct Tree {
  double* buf;      /**< 5 d values. */
  size_t n_valid;   /**< States inside the slice. */
  bool valid;       /**< No divergence or U-turn. */
  bool diverged;    /**< A leaf diverged. */
  double alpha_sum; /**< Sum of leaf acceptances. */
  size_t n_alpha;   /**< Leaves. */
} Tree;

#define MQ(t, d) ((t)->buf)
#define MP(t, d) ((t)->buf + (d))
#define PQ(t, d) ((t)->buf + 2 * (d))
#define PP(t, d) ((t)->buf + 3 * (d))
#define PROP(t, d) ((t)->buf + 4 * (d))

static void copy(double* dst, const double* src, size_t d) {
  if (d) memcpy(dst, src, d * sizeof(double));
}

static bool no_u_turn(const double* q_minus, const double* q_plus, const double* r_minus, const double* r_plus,
                      size_t d) {
  double dot_minus = 0.0, dot_plus = 0.0;
  for (size_t i = 0; i < d; ++i) {
    const double diff = q_plus[i] - q_minus[i];
    dot_minus += diff * r_minus[i];
    dot_plus += diff * r_plus[i];
  }
  return dot_minus >= 0.0 && dot_plus >= 0.0;
}

static datamunge_status build_tree(const Ctx* c, const double* q, const double* p, int v, size_t j, Tree* out) {
  const size_t d = c->d;
  if (j == 0) {
    DATAMUNGE_TRY(datamunge_bayes_leapfrog_step(c->f, q, d, p, d, (double)v * c->step_size, MQ(out, d), MP(out, d)));
    double h1 = 0.0;
    DATAMUNGE_TRY(datamunge_bayes_hamiltonian(c->f, MQ(out, d), d, MP(out, d), d, &h1));
    copy(PQ(out, d), MQ(out, d), d);
    copy(PP(out, d), MP(out, d), d);
    copy(PROP(out, d), MQ(out, d), d);
    out->n_valid = (c->log_u <= -h1) ? 1 : 0;
    out->valid = isfinite(h1) && (c->log_u < c->max_delta_error + (-h1));
    out->diverged = !out->valid;
    if (isfinite(h1)) {
      const double e = exp(c->h0 - h1);
      out->alpha_sum = e < 1.0 ? e : 1.0;
    } else {
      out->alpha_sum = 0.0;
    }
    out->n_alpha = 1;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(build_tree(c, q, p, v, j - 1, out));
  if (!out->valid) return DATAMUNGE_OK;
  Tree other;
  memset(&other, 0, sizeof other);
  other.buf = (double*)datamunge_alloc(d ? 5 * d * sizeof(double) : 1);
  if (!other.buf) return oom();
  datamunge_status st;
  if (v == -1) {
    st = build_tree(c, MQ(out, d), MP(out, d), v, j - 1, &other);
    if (st == DATAMUNGE_OK) {
      copy(MQ(out, d), MQ(&other, d), d);
      copy(MP(out, d), MP(&other, d), d);
    }
  } else {
    st = build_tree(c, PQ(out, d), PP(out, d), v, j - 1, &other);
    if (st == DATAMUNGE_OK) {
      copy(PQ(out, d), PQ(&other, d), d);
      copy(PP(out, d), PP(&other, d), d);
    }
  }
  if (st == DATAMUNGE_OK) {
    const size_t n_total = out->n_valid + other.n_valid;
    if (n_total > 0) {
      const double accept_prob = (double)other.n_valid / (double)n_total;
      double u = 0.0;
      st = datamunge_random_uniform01(c->rng, &u);
      if (st == DATAMUNGE_OK && u < accept_prob) copy(PROP(out, d), PROP(&other, d), d);
    }
  }
  if (st == DATAMUNGE_OK) {
    out->alpha_sum += other.alpha_sum;
    out->n_alpha += other.n_alpha;
    out->n_valid = out->n_valid + other.n_valid;
    out->valid = other.valid && no_u_turn(MQ(out, d), PQ(out, d), MP(out, d), PP(out, d), d);
    out->diverged = out->diverged || other.diverged;
  }
  datamunge_free(other.buf);
  return st;
}

/** @brief Allocates @p count elements of @p size bytes (at least one byte). */
static void* alloc_n(size_t count, size_t size) {
  if (size && count > SIZE_MAX / size) return NULL;
  const size_t bytes = count * size;
  return datamunge_alloc(bytes ? bytes : 1);
}

static datamunge_status run(const datamunge_bayes_NUTSOptions* o, const datamunge_optim_DifferentiableFunction* f,
                            const double* initial, size_t d, double* work, datamunge_bayes_NUTSResult* r) {
  double* q = work;
  double* r0 = q + d;
  double* minus_q = r0 + d;
  double* minus_p = minus_q + d;
  double* plus_q = minus_p + d;
  double* plus_p = plus_q + d;
  double* proposal = plus_p + d;
  Tree subtree;
  memset(&subtree, 0, sizeof subtree);
  subtree.buf = proposal + d;
  copy(q, initial, d);
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  datamunge_bayes_DualAveraging adaptation;
  datamunge_bayes_DualAveraging_init(&adaptation, o->initial_step_size, o->target_accept_rate);
  Ctx c = {f, d, &rng, 0.0, o->initial_step_size, 0.0, o->max_delta_error};
  double accept_stat_sum = 0.0;
  const size_t total_iters = o->num_warmup + o->num_samples;
  for (size_t iter = 0; iter < total_iters; ++iter) {
    for (size_t i = 0; i < d; ++i) DATAMUNGE_TRY(datamunge_random_normal(&rng, &r0[i]));
    DATAMUNGE_TRY(datamunge_bayes_hamiltonian(f, q, d, r0, d, &c.h0));
    double u = 0.0;
    DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
    c.log_u = -c.h0 + log(u);
    copy(minus_q, q, d);
    copy(minus_p, r0, d);
    copy(plus_q, q, d);
    copy(plus_p, r0, d);
    copy(proposal, q, d);
    size_t n = 1, j = 0, n_alpha = 0;
    bool s = true, diverged = false;
    double alpha_sum = 0.0;
    while (s && j < o->max_tree_depth) {
      DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
      const int v = (u < 0.5) ? -1 : 1;
      if (v == -1) {
        DATAMUNGE_TRY(build_tree(&c, minus_q, minus_p, v, j, &subtree));
        copy(minus_q, MQ(&subtree, d), d);
        copy(minus_p, MP(&subtree, d), d);
      } else {
        DATAMUNGE_TRY(build_tree(&c, plus_q, plus_p, v, j, &subtree));
        copy(plus_q, PQ(&subtree, d), d);
        copy(plus_p, PP(&subtree, d), d);
      }
      if (subtree.valid && subtree.n_valid > 0) {
        const double ratio = (double)subtree.n_valid / (double)n;
        const double accept_prob = ratio < 1.0 ? ratio : 1.0;
        DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
        if (u < accept_prob) copy(proposal, PROP(&subtree, d), d);
      }
      n += subtree.n_valid;
      alpha_sum += subtree.alpha_sum;
      n_alpha += subtree.n_alpha;
      diverged = diverged || subtree.diverged;
      s = subtree.valid && no_u_turn(minus_q, plus_q, minus_p, plus_p, d);
      ++j;
    }
    copy(q, proposal, d);
    if (diverged) ++r->num_divergences;
    const double iter_accept_stat = n_alpha > 0 ? alpha_sum / (double)n_alpha : 0.0;
    accept_stat_sum += iter_accept_stat;
    if (iter < o->num_warmup) {
      const size_t k = r->warmup_count++;
      copy(r->warmup_samples + k * d, q, d);
      r->warmup_step_size[k] = c.step_size;
      r->warmup_accept_stat[k] = iter_accept_stat;
      r->warmup_tree_depth[k] = (int)j;
      datamunge_bayes_DualAveraging_update(&adaptation, iter_accept_stat);
      c.step_size = adaptation.step_size;
      if (iter + 1 == o->num_warmup) c.step_size = datamunge_bayes_DualAveraging_finalized_step_size(&adaptation);
    } else {
      const size_t k = r->sample_count++;
      copy(r->samples + k * d, q, d);
      r->divergent[k] = diverged ? 1 : 0;
      r->tree_depth[k] = (int)j;
      r->n_leapfrog[k] = (int)n_alpha;
      r->energy[k] = c.h0;
      r->accept_stat[k] = iter_accept_stat;
    }
  }
  r->accept_rate = accept_stat_sum / (double)total_iters;
  r->final_step_size = c.step_size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_nuts_sample(const datamunge_bayes_NUTSOptions* options,
                                             const datamunge_optim_DifferentiableFunction* log_posterior,
                                             const double* initial, size_t d, datamunge_bayes_NUTSResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_NUTSOptions o = options ? *options : datamunge_bayes_NUTSOptions_default();
  if (d > SIZE_MAX / sizeof(double) / 16) return oom();
  datamunge_bayes_NUTSResult r;
  memset(&r, 0, sizeof r);
  r.dim = d;
  const size_t ns = o.num_samples, nw = o.num_warmup;
  const bool big = (d && (ns > SIZE_MAX / d || nw > SIZE_MAX / d));
  double* work = (double*)alloc_n(12 * d, sizeof(double));
  if (!big) {
    r.samples = (double*)alloc_n(ns * d, sizeof(double));
    r.divergent = (int*)alloc_n(ns, sizeof(int));
    r.tree_depth = (int*)alloc_n(ns, sizeof(int));
    r.n_leapfrog = (int*)alloc_n(ns, sizeof(int));
    r.energy = (double*)alloc_n(ns, sizeof(double));
    r.accept_stat = (double*)alloc_n(ns, sizeof(double));
    r.warmup_samples = (double*)alloc_n(nw * d, sizeof(double));
    r.warmup_step_size = (double*)alloc_n(nw, sizeof(double));
    r.warmup_accept_stat = (double*)alloc_n(nw, sizeof(double));
    r.warmup_tree_depth = (int*)alloc_n(nw, sizeof(int));
  }
  datamunge_status st;
  if (big || !work || !r.samples || !r.divergent || !r.tree_depth || !r.n_leapfrog || !r.energy || !r.accept_stat ||
      !r.warmup_samples || !r.warmup_step_size || !r.warmup_accept_stat || !r.warmup_tree_depth)
    st = oom();
  else
    st = run(&o, log_posterior, initial, d, work, &r);
  datamunge_free(work);
  if (st != DATAMUNGE_OK) {
    datamunge_bayes_NUTSResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_nuts_sample_chains(const datamunge_bayes_NUTSOptions* options,
                                                    const datamunge_optim_DifferentiableFunction* log_posterior,
                                                    const double* initial, size_t d, size_t num_chains,
                                                    datamunge_bayes_NUTSResult* out) {
  if (num_chains == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NUTS::sample_chains: num_chains must be at least 1");
  const datamunge_bayes_NUTSOptions base = options ? *options : datamunge_bayes_NUTSOptions_default();
  for (size_t k = 0; k < num_chains; ++k) memset(&out[k], 0, sizeof out[k]);
  for (size_t k = 0; k < num_chains; ++k) {
    datamunge_bayes_NUTSOptions o = base;
    o.seed = base.seed + k;
    const datamunge_status st = datamunge_bayes_nuts_sample(&o, log_posterior, initial, d, &out[k]);
    if (st != DATAMUNGE_OK) {
      for (size_t i = 0; i < k; ++i) datamunge_bayes_NUTSResult_free(&out[i]);
      return st;
    }
  }
  return DATAMUNGE_OK;
}
