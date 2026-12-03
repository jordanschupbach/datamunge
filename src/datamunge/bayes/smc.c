/** @file smc.c
 *  @brief Tempered sequential Monte Carlo sampler (see smc.h).
 */
#include <datamunge/bayes/smc.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_bayes_SmcResult_free(datamunge_bayes_SmcResult* r) {
  if (!r) return;
  datamunge_free(r->particles);
  datamunge_free(r->log_weights);
  datamunge_free(r->log_likelihoods);
  datamunge_free(r->stages);
  datamunge_free(r->ancestors);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "sequential_monte_carlo: out of memory");
}

/* log(sum(exp(v))); the maximum is the first element not less than any later one. */
static double log_sum_exp(const double* v, size_t n) {
  size_t largest = 0;
  for (size_t i = 1; i < n; ++i)
    if (v[largest] < v[i]) largest = i;
  const double m = v[largest];
  if (!isfinite(m)) return m;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += exp(v[i] - m);
  return m + log(s);
}

static double ess_of(const double* lw, size_t n) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += exp(2 * lw[i]);
  return 1 / s;
}

/* Conditional ESS fraction for a temperature step; a and b are n-value scratch arrays. */
static double conditional_ess(const double* lw, const double* ll, size_t n, double delta, double* log_increment,
                              double* a, double* b) {
  for (size_t i = 0; i < n; ++i) {
    a[i] = lw[i] + delta * ll[i];
    b[i] = lw[i] + 2 * delta * ll[i];
  }
  *log_increment = log_sum_exp(a, n);
  return exp(2 * *log_increment - log_sum_exp(b, n));
}

/* Lower Cholesky factor of c (d x d) with jitter escalation, identity fallback. */
static void cholesky(const double* c, size_t d, double* l) {
  double jitter = 0;
  for (int attempt = 0; attempt < 30; ++attempt) {
    for (size_t i = 0; i < d * d; ++i) l[i] = 0.0;
    bool ok = true;
    for (size_t j = 0; j < d && ok; ++j) {
      double s = c[j * d + j] + jitter;
      for (size_t k = 0; k < j; ++k) s -= l[j * d + k] * l[j * d + k];
      if (!(s > 0)) {
        ok = false;
        break;
      }
      l[j * d + j] = sqrt(s);
      for (size_t i = j + 1; i < d; ++i) {
        double t = c[i * d + j];
        for (size_t k = 0; k < j; ++k) t -= l[i * d + k] * l[j * d + k];
        l[i * d + j] = t / l[j * d + j];
      }
    }
    if (ok) return;
    double scale = 0;
    for (size_t j = 0; j < d; ++j)
      if (scale < fabs(c[j * d + j])) scale = fabs(c[j * d + j]);
    jitter = jitter == 0 ? 1e-10 * (scale < 1e-300 ? 1e-300 : scale) : jitter * 10;
  }
  for (size_t i = 0; i < d * d; ++i) l[i] = 0.0;
  for (size_t j = 0; j < d; ++j) l[j * d + j] = 1;
}

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* grown = datamunge_realloc(*data, cap * elem);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_sequential_monte_carlo(datamunge_optim_ArbitraryFunction log_prior,
                                                        datamunge_optim_ArbitraryFunction log_likelihood,
                                                        datamunge_bayes_SmcPriorSampler prior_sampler,
                                                        void* prior_user, const datamunge_bayes_SmcOptions* options,
                                                        datamunge_bayes_SmcResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_SmcOptions o = *options;
  const size_t n = o.particles;
  if (n < 2 || !(o.target_cess > 0 && o.target_cess < 1) ||
      !(o.resample_threshold >= 0 && o.resample_threshold <= 1) || !(o.initial_scale > 0) ||
      !(o.target_acceptance > 0 && o.target_acceptance < 1) || o.max_stages == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sequential_monte_carlo: bad options");
  const double* schedule = o.temperatures;
  const size_t schedule_size = o.temperature_count;
  if (schedule_size) {
    if (schedule[schedule_size - 1] != 1.0 || !(schedule[0] > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "sequential_monte_carlo: the schedule must rise from above 0 to 1");
    for (size_t j = 1; j < schedule_size; ++j)
      if (!(schedule[j] > schedule[j - 1]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sequential_monte_carlo: the schedule must increase");
  }
  if (n > SIZE_MAX / (7 * sizeof(double))) return no_memory();
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, o.seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  datamunge_status st = DATAMUNGE_OK;
  double* scalars = datamunge_alloc(5 * n * sizeof(double));
  double *x = NULL, *nx = NULL, *mean = NULL, *cov = NULL, *chol = NULL, *z = NULL, *y = NULL;
  size_t stages_capacity = 0, ancestors_capacity = 0;
  out->log_weights = datamunge_alloc(n * sizeof(double));
  out->log_likelihoods = datamunge_alloc(n * sizeof(double));
  if (!scalars || !out->log_weights || !out->log_likelihoods) {
    st = no_memory();
    goto done;
  }
  double *lp = scalars, *nlp = scalars + n, *nll = scalars + 2 * n, *ta = scalars + 3 * n, *tb = scalars + 4 * n;
  double *ll = out->log_likelihoods, *lw = out->log_weights;
  for (size_t i = 0; i < n; ++i) lw[i] = -log((double)n);
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) {
    const double* draw = NULL;
    size_t size = 0;
    if ((st = prior_sampler(&rng, prior_user, &draw, &size)) != DATAMUNGE_OK) goto done;
    if (i == 0 && size) {
      d = size;
      if (n > SIZE_MAX / sizeof(double) / d || d > SIZE_MAX / sizeof(double) / d) {
        st = no_memory();
        goto done;
      }
      x = datamunge_alloc(n * d * sizeof(double));
      nx = datamunge_alloc(n * d * sizeof(double));
      mean = datamunge_alloc(3 * d * sizeof(double));
      cov = datamunge_alloc(d * d * sizeof(double));
      chol = datamunge_alloc(d * d * sizeof(double));
      if (!x || !nx || !mean || !cov || !chol) {
        st = no_memory();
        goto done;
      }
      z = mean + d;
      y = mean + 2 * d;
    }
    if (!size || size != d) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "sequential_monte_carlo: prior draws must share a nonzero dimension");
      goto done;
    }
    memcpy(x + i * d, draw, d * sizeof(double));
    if ((st = log_prior.evaluate(log_prior.self, x + i * d, d, &lp[i])) != DATAMUNGE_OK ||
        (st = log_likelihood.evaluate(log_likelihood.self, x + i * d, d, &ll[i])) != DATAMUNGE_OK)
      goto done;
    if (!isfinite(ll[i]) || !isfinite(lp[i])) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "sequential_monte_carlo: prior or likelihood not finite at a prior draw");
      goto done;
    }
  }
  out->particle_count = n;
  out->dim = d;
  double phi = 0, scale = o.initial_scale;
  while (phi < 1) {
    if (out->stage_count >= (schedule_size ? schedule_size : o.max_stages)) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sequential_monte_carlo: too many tempering stages");
      goto done;
    }
    double next = 1, inc = 0;
    if (schedule_size) {
      next = schedule[out->stage_count];
      conditional_ess(lw, ll, n, next - phi, &inc, ta, tb);
    } else if (conditional_ess(lw, ll, n, 1 - phi, &inc, ta, tb) < o.target_cess) {
      double lo = 0, hi = 1 - phi;
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        double tmp = 0;
        if (conditional_ess(lw, ll, n, mid, &tmp, ta, tb) >= o.target_cess)
          lo = mid;
        else
          hi = mid;
      }
      next = phi + (lo < 1e-12 ? 1e-12 : lo);
      conditional_ess(lw, ll, n, next - phi, &inc, ta, tb);
    }
    for (size_t i = 0; i < n; ++i) lw[i] += (next - phi) * ll[i];
    const double norm = log_sum_exp(lw, n);
    for (size_t i = 0; i < n; ++i) lw[i] -= norm;
    phi = next;
    if ((st = grow((void**)&out->stages, &stages_capacity, out->stage_count + 1, sizeof *out->stages)) !=
        DATAMUNGE_OK)
      goto done;
    datamunge_bayes_SmcStage stage;
    memset(&stage, 0, sizeof stage);
    stage.temperature = phi;
    stage.log_increment = inc;
    stage.ess = ess_of(lw, n);
    out->log_evidence += inc;
    if (stage.ess < o.resample_threshold * (double)n) {
      stage.resampled = true;
      double u = 0;
      if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
      u /= (double)n;
      size_t pool = 0;
      for (size_t s = 0; s < out->stage_count; ++s) pool += out->stages[s].ancestor_count;
      if (pool > SIZE_MAX - n ||
          (st = grow((void**)&out->ancestors, &ancestors_capacity, pool + n, sizeof *out->ancestors)) !=
              DATAMUNGE_OK) {
        if (st == DATAMUNGE_OK) st = no_memory();
        goto done;
      }
      stage.ancestors_offset = pool;
      stage.ancestor_count = n;
      double cum = exp(lw[0]);
      size_t j = 0;
      for (size_t i = 0; i < n; ++i) {
        const double target = u + (double)i / (double)n;
        while (cum < target && j + 1 < n) cum += exp(lw[++j]);
        out->ancestors[pool + i] = j;
        memcpy(nx + i * d, x + j * d, d * sizeof(double));
        nlp[i] = lp[j];
        nll[i] = ll[j];
      }
      double* swap = x;
      x = nx;
      nx = swap;
      memcpy(lp, nlp, n * sizeof(double));
      memcpy(ll, nll, n * sizeof(double));
      for (size_t i = 0; i < n; ++i) lw[i] = -log((double)n);
    }
    for (size_t a = 0; a < d; ++a) mean[a] = 0.0;
    for (size_t i = 0; i < d * d; ++i) cov[i] = 0.0;
    for (size_t i = 0; i < n; ++i)
      for (size_t a = 0; a < d; ++a) mean[a] += exp(lw[i]) * x[i * d + a];
    for (size_t i = 0; i < n; ++i)
      for (size_t a = 0; a < d; ++a)
        for (size_t b = 0; b < d; ++b)
          cov[a * d + b] += exp(lw[i]) * (x[i * d + a] - mean[a]) * (x[i * d + b] - mean[b]);
    if (o.proposal == DATAMUNGE_BAYES_SMC_PROPOSAL_DIAGONAL)
      for (size_t a = 0; a < d; ++a)
        for (size_t b = 0; b < d; ++b)
          if (a != b) cov[a * d + b] = 0;
    cholesky(cov, d, chol);
    const double step = 2.38 * scale / sqrt((double)d);
    size_t accepted = 0, proposed = 0;
    for (size_t sweep = 0; sweep < o.mcmc_steps; ++sweep)
      for (size_t i = 0; i < n; ++i) {
        for (size_t a = 0; a < d; ++a)
          if ((st = datamunge_random_normal(&rng, &z[a])) != DATAMUNGE_OK) goto done;
        for (size_t a = 0; a < d; ++a) {
          double s = 0;
          for (size_t b = 0; b <= a; ++b) s += chol[a * d + b] * z[b];
          y[a] = x[i * d + a] + step * s;
        }
        ++proposed;
        double lpy = 0, lly = 0, u = 0;
        if ((st = log_prior.evaluate(log_prior.self, y, d, &lpy)) != DATAMUNGE_OK) goto done;
        if (!isfinite(lpy)) continue;
        if ((st = log_likelihood.evaluate(log_likelihood.self, y, d, &lly)) != DATAMUNGE_OK) goto done;
        if (isnan(lly)) continue;
        const double log_ratio = lpy + phi * lly - lp[i] - phi * ll[i];
        if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
        if (log(u) < log_ratio) {
          memcpy(x + i * d, y, d * sizeof(double));
          lp[i] = lpy;
          ll[i] = lly;
          ++accepted;
        }
      }
    stage.acceptance_rate = proposed ? (double)accepted / (double)proposed : 0.0;
    stage.scale = scale;
    scale *= exp(stage.acceptance_rate - o.target_acceptance);
    out->stages[out->stage_count++] = stage;
  }
  out->particles = x;
  x = NULL;
  out->ess = ess_of(lw, n);
done:
  datamunge_free(scalars);
  datamunge_free(x);
  datamunge_free(nx);
  datamunge_free(mean);
  datamunge_free(cov);
  datamunge_free(chol);
  if (st != DATAMUNGE_OK) datamunge_bayes_SmcResult_free(out);
  return st;
}
