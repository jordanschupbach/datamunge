/** @file advi.c
 *  @brief ADVI: support transforms, reparameterised ELBO gradients and adaptive step sizes
 *         (see advi.h).
 */
#include <datamunge/bayes/advi.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_bayes_AdviResult_free(datamunge_bayes_AdviResult* r) {
  if (!r) return;
  datamunge_free(r->mean);
  datamunge_free(r->cholesky);
  datamunge_free(r->elbo_history);
  datamunge_free(r->draws);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "advi: out of memory"); }

static double logistic(double x) {
  const double z = exp(-fabs(x));
  return x >= 0 ? 1 / (1 + z) : z / (1 + z);
}

/* Image of one unconstrained coordinate with its log-Jacobian and derivatives. */
typedef struct mapped {
  double theta, dtheta, log_jac, dlog_jac;
} mapped;

static mapped forward(const datamunge_bayes_ParameterSupport* s, double z) {
  mapped m = {z, 1, 0, 0};
  switch (s->kind) {
    case DATAMUNGE_BAYES_SUPPORT_KIND_LOWER:
      m.theta = s->lower + exp(z);
      m.dtheta = exp(z);
      m.log_jac = z;
      m.dlog_jac = 1;
      break;
    case DATAMUNGE_BAYES_SUPPORT_KIND_UPPER:
      m.theta = s->upper - exp(z);
      m.dtheta = -exp(z);
      m.log_jac = z;
      m.dlog_jac = 1;
      break;
    case DATAMUNGE_BAYES_SUPPORT_KIND_INTERVAL: {
      const double p = logistic(z), w = s->upper - s->lower;
      /* log p + log(1 - p) = -|z| - 2 log(1 + exp(-|z|)). */
      m.theta = s->lower + w * p;
      m.dtheta = w * p * (1 - p);
      m.log_jac = log(w) - fabs(z) - 2 * log1p(exp(-fabs(z)));
      m.dlog_jac = 1 - 2 * p;
      break;
    }
    default:
      break;
  }
  return m;
}

static datamunge_status inverse(const datamunge_bayes_ParameterSupport* s, double t, double* out) {
  switch (s->kind) {
    case DATAMUNGE_BAYES_SUPPORT_KIND_REAL:
      *out = t;
      return DATAMUNGE_OK;
    case DATAMUNGE_BAYES_SUPPORT_KIND_LOWER:
      if (!(t > s->lower)) break;
      *out = log(t - s->lower);
      return DATAMUNGE_OK;
    case DATAMUNGE_BAYES_SUPPORT_KIND_UPPER:
      if (!(t < s->upper)) break;
      *out = log(s->upper - t);
      return DATAMUNGE_OK;
    case DATAMUNGE_BAYES_SUPPORT_KIND_INTERVAL: {
      if (!(t > s->lower && t < s->upper)) break;
      const double p = (t - s->lower) / (s->upper - s->lower);
      *out = log(p) - log1p(-p);
      return DATAMUNGE_OK;
    }
    default:
      break;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: initial value outside its support");
}

/* Problem state; variational parameters are flattened as mu (d) then omega (d) or the
 * row-major lower factor (d * d). */
typedef struct problem {
  datamunge_optim_DifferentiableFunction f;
  const datamunge_bayes_ParameterSupport* supports;
  const datamunge_bayes_AdviOptions* o;
  size_t d, np;
  bool mf;
  datamunge_random_Source* rng;
  double *theta, *dtheta, *dlog_jac, *z, *eps, *gz, *g, *s, *sorted;
  double* rel;
  size_t rel_capacity;
} problem;

static void draw(const problem* p, const double* v, const double* eps, double* z) {
  const size_t d = p->d;
  for (size_t a = 0; a < d; ++a) {
    if (p->mf) {
      z[a] = v[a] + exp(v[d + a]) * eps[a];
    } else {
      double s = v[a];
      for (size_t b = 0; b <= a; ++b) s += v[d + a * d + b] * eps[b];
      z[a] = s;
    }
  }
}

static datamunge_status log_joint(problem* p, const double* z, bool grad, double* out) {
  const size_t d = p->d;
  double lj = 0;
  for (size_t a = 0; a < d; ++a) {
    const mapped m = forward(&p->supports[a], z[a]);
    p->theta[a] = m.theta;
    p->dtheta[a] = m.dtheta;
    p->dlog_jac[a] = m.dlog_jac;
    lj += m.log_jac;
  }
  double lp = 0;
  DATAMUNGE_TRY(p->f.evaluate(p->f.self, p->theta, d, &lp));
  if (grad) {
    const double* g = NULL;
    size_t size = 0;
    DATAMUNGE_TRY(p->f.gradient(p->f.self, p->theta, d, &g, &size));
    if (size != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: gradient has the wrong length");
    for (size_t a = 0; a < d; ++a) p->gz[a] = g[a] * p->dtheta[a] + p->dlog_jac[a];
  }
  *out = lp + lj;
  return DATAMUNGE_OK;
}

static double entropy(const problem* p, const double* v) {
  const size_t d = p->d;
  double s = 0.5 * (double)d * (1 + log(2 * 3.141592653589793238462643383279502884));
  for (size_t a = 0; a < d; ++a) s += p->mf ? v[d + a] : log(fabs(v[d + a * d + a]));
  return s;
}

static datamunge_status elbo(problem* p, const double* v, double* out) {
  double s = 0;
  for (size_t k = 0; k < p->o->elbo_samples; ++k) {
    for (size_t a = 0; a < p->d; ++a) DATAMUNGE_TRY(datamunge_random_normal(p->rng, &p->eps[a]));
    draw(p, v, p->eps, p->z);
    double value = 0;
    DATAMUNGE_TRY(log_joint(p, p->z, false, &value));
    s += value;
  }
  *out = s / (double)p->o->elbo_samples + entropy(p, v);
  return DATAMUNGE_OK;
}

static datamunge_status gradient(problem* p, const double* v) {
  const size_t d = p->d;
  double* g = p->g;
  for (size_t j = 0; j < p->np; ++j) g[j] = 0.0;
  const double w = 1.0 / (double)p->o->gradient_samples;
  for (size_t k = 0; k < p->o->gradient_samples; ++k) {
    for (size_t a = 0; a < d; ++a) DATAMUNGE_TRY(datamunge_random_normal(p->rng, &p->eps[a]));
    draw(p, v, p->eps, p->z);
    double unused = 0;
    DATAMUNGE_TRY(log_joint(p, p->z, true, &unused));
    for (size_t a = 0; a < d; ++a) {
      g[a] += w * p->gz[a];
      if (p->mf) {
        g[d + a] += w * p->gz[a] * p->eps[a] * exp(v[d + a]);
      } else {
        for (size_t b = 0; b <= a; ++b) g[d + a * d + b] += w * p->gz[a] * p->eps[b];
      }
    }
  }
  for (size_t a = 0; a < d; ++a) {
    if (p->mf)
      g[d + a] += 1;
    else
      g[d + a * d + a] += 1 / v[d + a * d + a];
  }
  return DATAMUNGE_OK;
}

static void apply(const problem* p, double* v, const double* step) {
  const size_t d = p->d;
  for (size_t a = 0; a < d; ++a) v[a] += step[a];
  if (p->mf) {
    for (size_t a = 0; a < d; ++a) v[d + a] += step[d + a];
  } else {
    for (size_t a = 0; a < d; ++a)
      for (size_t b = 0; b <= a; ++b) v[d + a * d + b] += step[d + a * d + b];
  }
}

/* libstdc++'s __insertion_sort (std::sort's algorithm for at most 16 elements). */
static void insertion_sort(double* x, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const double val = x[i];
    if (val < x[0]) {
      memmove(x + 1, x, i * sizeof *x);
      x[0] = val;
    } else {
      size_t j = i;
      while (val < x[j - 1]) {
        x[j] = x[j - 1];
        --j;
      }
      x[j] = val;
    }
  }
}

static datamunge_status push_history(datamunge_bayes_AdviResult* r, size_t* capacity, double e) {
  if (r->elbo_count == *capacity) {
    const size_t cap = *capacity ? 2 * *capacity : 16;
    if (cap > SIZE_MAX / sizeof(double)) return no_memory();
    double* grown = datamunge_realloc(r->elbo_history, cap * sizeof(double));
    if (!grown) return no_memory();
    r->elbo_history = grown;
    *capacity = cap;
  }
  r->elbo_history[r->elbo_count++] = e;
  return DATAMUNGE_OK;
}

/* Adaptive stochastic gradient ascent; *ok is false on a nonfinite gradient or ELBO. */
static datamunge_status optimise(problem* p, double* v, double eta, size_t iterations, bool monitor,
                                 datamunge_bayes_AdviResult* result, size_t* history_capacity, bool* ok) {
  const datamunge_bayes_AdviOptions* o = p->o;
  const size_t computed = (size_t)(0.1 * (double)o->max_iterations / (double)o->eval_every);
  const size_t window = computed < 2 ? 2 : computed;
  size_t rel_count = 0;
  bool s_empty = true;
  double previous = NAN;
  *ok = false;
  for (size_t k = 1; k <= iterations; ++k) {
    DATAMUNGE_TRY(gradient(p, v));
    double* g = p->g;
    for (size_t j = 0; j < p->np; ++j)
      if (!isfinite(g[j])) return DATAMUNGE_OK;
    if (s_empty) {
      for (size_t j = 0; j < p->np; ++j) p->s[j] = g[j] * g[j];
      s_empty = false;
    } else {
      for (size_t j = 0; j < p->np; ++j) p->s[j] = 0.1 * g[j] * g[j] + 0.9 * p->s[j];
    }
    const double base = eta * pow((double)k, -0.5 + 1e-16);
    for (size_t j = 0; j < p->np; ++j) g[j] *= base / (1 + sqrt(p->s[j]));
    apply(p, v, g);
    if (monitor && k % o->eval_every == 0) {
      double e = 0;
      DATAMUNGE_TRY(elbo(p, v, &e));
      if (!isfinite(e)) return DATAMUNGE_OK;
      DATAMUNGE_TRY(push_history(result, history_capacity, e));
      result->iterations = k;
      if (isfinite(previous)) {
        if (rel_count == p->rel_capacity) {
          const size_t cap = p->rel_capacity ? 2 * p->rel_capacity : 16;
          if (cap > SIZE_MAX / sizeof(double)) return no_memory();
          double* r = datamunge_realloc(p->rel, cap * sizeof(double));
          double* sorted = r ? datamunge_realloc(p->sorted, cap * sizeof(double)) : NULL;
          if (r) p->rel = r;
          if (!r || !sorted) return no_memory();
          p->sorted = sorted;
          p->rel_capacity = cap;
        }
        p->rel[rel_count++] = fabs((e - previous) / e);
        if (rel_count > window) {
          memmove(p->rel, p->rel + 1, (rel_count - 1) * sizeof(double));
          --rel_count;
        }
        double mean = 0;
        for (size_t i = 0; i < rel_count; ++i) mean += p->rel[i] / (double)rel_count;
        memcpy(p->sorted, p->rel, rel_count * sizeof(double));
        insertion_sort(p->sorted, rel_count);
        const size_t m = rel_count;
        const double median = m % 2 ? p->sorted[m / 2] : 0.5 * (p->sorted[m / 2 - 1] + p->sorted[m / 2]);
        if (mean < o->tolerance || median < o->tolerance) {
          result->converged = true;
          *ok = true;
          return DATAMUNGE_OK;
        }
      }
      previous = e;
    }
    if (monitor) result->iterations = k;
  }
  *ok = true;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_advi(datamunge_optim_DifferentiableFunction f, const double* initial, size_t d,
                                      const datamunge_bayes_AdviOptions* options, datamunge_bayes_AdviResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_bayes_AdviOptions* o = options;
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: empty initial value");
  if (o->support_count && o->support_count != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: one support per parameter is required");
  if (o->gradient_samples == 0 || o->elbo_samples == 0 || o->eval_every == 0 || o->max_iterations == 0 ||
      !(o->tolerance > 0) || o->step_size < 0 || o->adapt_iterations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: bad options");
  const bool mf = o->family == DATAMUNGE_BAYES_ADVI_FAMILY_MEAN_FIELD;
  if (d >= SIZE_MAX / 64 / (d + 6)) return no_memory();
  const size_t np = d + (mf ? d : d * d);
  problem p;
  memset(&p, 0, sizeof p);
  datamunge_status st = DATAMUNGE_OK;
  datamunge_bayes_ParameterSupport* supports = datamunge_alloc(d * sizeof *supports);
  double* work = datamunge_alloc((6 * d + 4 * np) * sizeof(double));
  size_t history_capacity = 0;
  if (!supports || !work) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < d; ++a) {
    if (o->support_count) {
      supports[a] = o->supports[a];
    } else {
      supports[a].kind = DATAMUNGE_BAYES_SUPPORT_KIND_REAL;
      supports[a].lower = 0.0;
      supports[a].upper = 1.0;
    }
  }
  for (size_t a = 0; a < d; ++a) {
    const datamunge_bayes_ParameterSupport* s = &supports[a];
    if (s->kind < DATAMUNGE_BAYES_SUPPORT_KIND_REAL || s->kind > DATAMUNGE_BAYES_SUPPORT_KIND_INTERVAL ||
        (s->kind == DATAMUNGE_BAYES_SUPPORT_KIND_INTERVAL && !(s->upper > s->lower)) || !isfinite(s->lower) ||
        !isfinite(s->upper)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "advi: invalid support bounds");
      goto done;
    }
  }
  double* start = work;
  double* v = work + np;
  p.g = work + 2 * np;
  p.s = work + 3 * np;
  p.theta = work + 4 * np;
  p.dtheta = p.theta + d;
  p.dlog_jac = p.theta + 2 * d;
  p.z = p.theta + 3 * d;
  p.eps = p.theta + 4 * d;
  p.gz = p.theta + 5 * d;
  for (size_t j = 0; j < np; ++j) start[j] = 0.0;
  for (size_t a = 0; a < d; ++a)
    if ((st = inverse(&supports[a], initial[a], &start[a])) != DATAMUNGE_OK) goto done;
  if (!mf)
    for (size_t a = 0; a < d; ++a) start[d + a * d + a] = 1;
  p.f = f;
  p.supports = supports;
  p.o = o;
  p.d = d;
  p.np = np;
  p.mf = mf;
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  p.rng = &rng;
  double eta = o->step_size;
  bool ok = false;
  if (eta == 0) {
    static const double candidates[5] = {100.0, 10.0, 1.0, 0.1, 0.01};
    double best = -INFINITY;
    for (size_t c = 0; c < 5; ++c) {
      memcpy(v, start, np * sizeof(double));
      double e = -INFINITY;
      st = optimise(&p, v, candidates[c], o->adapt_iterations, false, NULL, NULL, &ok);
      if (st == DATAMUNGE_OK && ok) st = elbo(&p, v, &e);
      if (st == DATAMUNGE_NO_MEMORY) goto done;
      if (st != DATAMUNGE_OK) e = -INFINITY;
      st = DATAMUNGE_OK;
      if (isfinite(e) && e > best) {
        best = e;
        eta = candidates[c];
      }
    }
    if (eta == 0) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "advi: every candidate step size diverged");
      goto done;
    }
  }
  memcpy(v, start, np * sizeof(double));
  if ((st = optimise(&p, v, eta, o->max_iterations, true, out, &history_capacity, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "advi: the optimisation diverged; try a smaller step size");
    goto done;
  }
  out->step_size = eta;
  out->dim = d;
  out->mean = datamunge_alloc(d * sizeof(double));
  out->cholesky = datamunge_calloc(d * d, sizeof(double));
  if (!out->mean || !out->cholesky) {
    st = no_memory();
    goto done;
  }
  memcpy(out->mean, v, d * sizeof(double));
  for (size_t a = 0; a < d; ++a) {
    if (mf) {
      out->cholesky[a * d + a] = exp(v[d + a]);
    } else {
      for (size_t b = 0; b <= a; ++b) out->cholesky[a * d + b] = v[d + a * d + b];
    }
  }
  /* Report a factor with a positive diagonal (the sign of a column is not identified). */
  if (o->family == DATAMUNGE_BAYES_ADVI_FAMILY_FULL_RANK)
    for (size_t b = 0; b < d; ++b)
      if (out->cholesky[b * d + b] < 0)
        for (size_t a = b; a < d; ++a) out->cholesky[a * d + b] = -out->cholesky[a * d + b];
  if (out->elbo_count) {
    out->elbo = out->elbo_history[out->elbo_count - 1];
  } else if ((st = elbo(&p, v, &out->elbo)) != DATAMUNGE_OK) {
    goto done;
  }
  if (o->output_draws) {
    if (o->output_draws > SIZE_MAX / sizeof(double) / d) {
      st = no_memory();
      goto done;
    }
    out->draws = datamunge_alloc(o->output_draws * d * sizeof(double));
    if (!out->draws) {
      st = no_memory();
      goto done;
    }
  }
  for (size_t k = 0; k < o->output_draws; ++k) {
    for (size_t a = 0; a < d; ++a)
      if ((st = datamunge_random_normal(&rng, &p.eps[a])) != DATAMUNGE_OK) goto done;
    draw(&p, v, p.eps, p.z);
    for (size_t a = 0; a < d; ++a) out->draws[k * d + a] = forward(&supports[a], p.z[a]).theta;
    ++out->draw_count;
  }
done:
  datamunge_free(supports);
  datamunge_free(work);
  datamunge_free(p.rel);
  datamunge_free(p.sorted);
  if (st != DATAMUNGE_OK) datamunge_bayes_AdviResult_free(out);
  return st;
}
