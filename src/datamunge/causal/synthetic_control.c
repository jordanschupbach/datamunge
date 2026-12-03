/** @file synthetic_control.c
 *  @brief Synthetic control weights, V search and placebo inference (see synthetic_control.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/synthetic_control.h>
#include <datamunge/optim/nelder_mead.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Allocates @p n doubles (at least one), or NULL on overflow/failure. */
static double* dalloc(size_t n) {
  if (n > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
}

static double dmax(double a, double b) { return a < b ? b : a; }

/** @brief Gaussian elimination with partial pivoting on copies; false when singular.
 *  @p a is n x n row-major, @p b has n values; @p work holds n * n + n doubles. */
static bool solve_dense(const double* a_in, const double* b_in, size_t n, double* x, double* work) {
  double* a = work;
  double* b = work + n * n;
  if (n) {
    memcpy(a, a_in, n * n * sizeof(double));
    memcpy(b, b_in, n * sizeof(double));
  }
  double scale = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) scale = dmax(scale, fabs(a[i * n + j]));
  for (size_t c = 0; c < n; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < n; ++r)
      if (fabs(a[r * n + c]) > fabs(a[piv * n + c])) piv = r;
    if (!(fabs(a[piv * n + c]) > 1e-13 * scale)) return false;
    for (size_t j = 0; j < n; ++j) {
      const double t = a[c * n + j];
      a[c * n + j] = a[piv * n + j];
      a[piv * n + j] = t;
    }
    const double t = b[c];
    b[c] = b[piv];
    b[piv] = t;
    for (size_t r = c + 1; r < n; ++r) {
      const double f = a[r * n + c] / a[c * n + c];
      for (size_t j = c; j < n; ++j) a[r * n + j] -= f * a[c * n + j];
      b[r] -= f * b[c];
    }
  }
  for (size_t i = 0; i < n; ++i) x[i] = 0.0;
  for (size_t i = n; i-- > 0;) {
    double s = b[i];
    for (size_t j = i + 1; j < n; ++j) s -= a[i * n + j] * x[j];
    x[i] = s / a[i * n + i];
  }
  return true;
}

/** @brief Scratch for the donor-weight QP with m donors. */
typedef struct Qp {
  size_t m;      /**< Donors. */
  double* h;     /**< m x m Hessian (regularised in place). */
  double* g;     /**< m linear terms. */
  size_t* f;     /**< Free set. */
  char* free_;   /**< Free flags. */
  double* kkt;   /**< (m + 1)^2 KKT matrix. */
  double* rhs;   /**< m + 1 right-hand side. */
  double* z;     /**< m + 1 solution. */
  double* solve; /**< (m + 1)^2 + m + 1 solver scratch. */
} Qp;

static void qp_free(Qp* q) {
  datamunge_free(q->h);
  datamunge_free(q->g);
  datamunge_free(q->f);
  datamunge_free(q->free_);
  datamunge_free(q->kkt);
  datamunge_free(q->rhs);
  datamunge_free(q->z);
  datamunge_free(q->solve);
  memset(q, 0, sizeof *q);
}

static datamunge_status qp_init(Qp* q, size_t m) {
  memset(q, 0, sizeof *q);
  q->m = m;
  if (m > SIZE_MAX / 8 / (m + 2)) return oom();
  const size_t n = m + 1;
  q->h = dalloc(m * m);
  q->g = dalloc(m);
  q->f = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  q->free_ = (char*)datamunge_alloc(m ? m : 1);
  q->kkt = dalloc(n * n);
  q->rhs = dalloc(n);
  q->z = dalloc(n);
  q->solve = dalloc(n * n + n);
  if (!q->h || !q->g || !q->f || !q->free_ || !q->kkt || !q->rhs || !q->z || !q->solve) {
    qp_free(q);
    return oom();
  }
  return DATAMUNGE_OK;
}

static double qp_gradient(const Qp* q, const double* w, size_t j) {
  double s = q->g[j];
  for (size_t k = 0; k < q->m; ++k) s += q->h[j * q->m + k] * w[k];
  return s;
}

/** @brief Active-set solve of min 0.5 w'Hw + g'w on the simplex (q->h and q->g filled). */
static datamunge_status simplex_qp(Qp* q, double* w) {
  const size_t m = q->m;
  double* h = q->h;
  double diag = 0;
  for (size_t j = 0; j < m; ++j) diag += h[j * m + j] / (double)m;
  for (size_t j = 0; j < m; ++j) h[j * m + j] += 1e-12 * dmax(diag, 1e-300);
  size_t start = 0;
  for (size_t j = 1; j < m; ++j)
    if (0.5 * h[j * m + j] + q->g[j] < 0.5 * h[start * m + start] + q->g[start]) start = j;
  for (size_t j = 0; j < m; ++j) {
    w[j] = 0.0;
    q->free_[j] = 0;
  }
  w[start] = 1;
  q->free_[start] = 1;
  for (size_t iter = 0; iter < 50 * m + 100; ++iter) {
    size_t nf = 0;
    for (size_t j = 0; j < m; ++j)
      if (q->free_[j]) q->f[nf++] = j;
    const size_t n = nf + 1;
    for (size_t k = 0; k < n * n; ++k) q->kkt[k] = 0.0;
    for (size_t k = 0; k < n; ++k) q->rhs[k] = 0.0;
    for (size_t a = 0; a < nf; ++a) {
      for (size_t b = 0; b < nf; ++b) q->kkt[a * n + b] = h[q->f[a] * m + q->f[b]];
      q->kkt[a * n + nf] = q->kkt[nf * n + a] = 1;
      q->rhs[a] = -q->g[q->f[a]];
    }
    q->rhs[nf] = 1;
    if (!solve_dense(q->kkt, q->rhs, n, q->z, q->solve))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "synthetic_control: singular donor-weight system");
    bool feasible = true;
    for (size_t a = 0; a < nf; ++a) feasible = feasible && q->z[a] >= 0;
    if (feasible) {
      for (size_t a = 0; a < nf; ++a) w[q->f[a]] = q->z[a];
      const double level = qp_gradient(q, w, q->f[0]);
      size_t enter = m;
      double best = -1e-12 * (1 + fabs(level));
      for (size_t j = 0; j < m; ++j) {
        if (q->free_[j]) continue;
        const double d = qp_gradient(q, w, j) - level;
        if (d < best) {
          best = d;
          enter = j;
        }
      }
      if (enter == m) return DATAMUNGE_OK;
      q->free_[enter] = 1;
    } else {
      double t = 1;
      size_t leave = m;
      for (size_t a = 0; a < nf; ++a) {
        const size_t fa = q->f[a];
        if (q->z[a] < 0 && w[fa] - q->z[a] > 0) {
          const double s = w[fa] / (w[fa] - q->z[a]);
          if (s < t) {
            t = s;
            leave = fa;
          }
        }
      }
      for (size_t a = 0; a < nf; ++a) w[q->f[a]] += t * (q->z[a] - w[q->f[a]]);
      if (leave < m) {
        w[leave] = 0;
        q->free_[leave] = 0;
      }
      for (size_t a = 0; a < nf; ++a)
        if (w[q->f[a]] <= 0) {
          w[q->f[a]] = 0;
          q->free_[q->f[a]] = 0;
        }
    }
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "synthetic_control: donor-weight QP did not converge");
}

/** @brief A standardised problem over a panel. */
typedef struct Problem {
  const datamunge_causal_SyntheticControlData* data; /**< The panel (k x m donors). */
  size_t k, m;                                       /**< Predictors and donors. */
  double* x1;                                        /**< k scaled treated predictors. */
  double* x0;                                        /**< k x m scaled donor predictors. */
  Qp qp;                                             /**< QP scratch. */
  double* v;                                         /**< k objective scratch. */
  double* w;                                         /**< m objective weights. */
} Problem;

static void problem_free(Problem* p) {
  datamunge_free(p->x1);
  datamunge_free(p->x0);
  datamunge_free(p->v);
  datamunge_free(p->w);
  qp_free(&p->qp);
}

/** @brief Donor weights for predictor weights @p v (k values) into @p w (m values). */
static datamunge_status weights_for(Problem* p, const double* v, double* w) {
  const size_t k = p->k, m = p->m;
  double total = 0.0;
  for (size_t r = 0; r < k; ++r) total += v[r];
  double* h = p->qp.h;
  double* g = p->qp.g;
  for (size_t a = 0; a < m * m; ++a) h[a] = 0.0;
  for (size_t a = 0; a < m; ++a) g[a] = 0.0;
  for (size_t r = 0; r < k; ++r) {
    const double vr = v[r] / total;
    if (vr == 0) continue;
    for (size_t a = 0; a < m; ++a) {
      g[a] -= vr * p->x0[r * m + a] * p->x1[r];
      for (size_t b = 0; b < m; ++b) h[a * m + b] += vr * p->x0[r * m + a] * p->x0[r * m + b];
    }
  }
  return simplex_qp(&p->qp, w);
}

static double fit_mspe(const datamunge_causal_SyntheticControlData* d, const double* w, size_t m) {
  double s = 0;
  for (size_t i = 0; i < d->fit_count; ++i) {
    const size_t t = d->fit_periods[i];
    double synth = 0;
    for (size_t j = 0; j < m; ++j) synth += d->donor_outcomes[t * d->outcome_cols + j] * w[j];
    s += (d->treated_outcome[t] - synth) * (d->treated_outcome[t] - synth);
  }
  return s / (double)d->fit_count;
}

/** @brief The V objective: outcome MSPE of the weights for |par|. */
static datamunge_status v_objective(void* self, const double* par, size_t n, double* value) {
  Problem* p = (Problem*)self;
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    p->v[i] = fabs(par[i]);
    total += p->v[i];
  }
  if (total <= 0) {
    *value = INFINITY;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(weights_for(p, p->v, p->w));
  *value = fit_mspe(p->data, p->w, p->m);
  return DATAMUNGE_OK;
}

/** @brief Normalised squared regression coefficients as a V start; false when unavailable. */
static datamunge_status regression_start(const Problem* p, double* v, bool* ok) {
  const datamunge_causal_SyntheticControlData* d = p->data;
  const size_t k = p->k, m = p->m, n = m + 1, q = k + 1;
  *ok = false;
  if (n < q) return DATAMUNGE_OK;
  double* xtx = dalloc(q * q);
  double* xty = dalloc(q);
  double* beta = dalloc(q);
  double* work = dalloc(q * q + q);
  datamunge_status st = DATAMUNGE_OK;
  if (!xtx || !xty || !beta || !work) {
    st = oom();
    goto done;
  }
#define DESIGN(u, c) ((c) == 0 ? 1.0 : ((u) == 0 ? p->x1[(c) - 1] : p->x0[((c) - 1) * m + (u) - 1]))
  for (size_t a = 0; a < q * q; ++a) xtx[a] = 0.0;
  for (size_t u = 0; u < n; ++u)
    for (size_t a = 0; a < q; ++a)
      for (size_t b = 0; b < q; ++b) xtx[a * q + b] += DESIGN(u, a) * DESIGN(u, b);
  for (size_t r = 0; r < k; ++r) v[r] = 0.0;
  for (size_t i = 0; i < d->fit_count; ++i) {
    const size_t t = d->fit_periods[i];
    for (size_t a = 0; a < q; ++a) xty[a] = 0.0;
    for (size_t u = 0; u < n; ++u) {
      const double z = u == 0 ? d->treated_outcome[t] : d->donor_outcomes[t * d->outcome_cols + u - 1];
      for (size_t a = 0; a < q; ++a) xty[a] += DESIGN(u, a) * z;
    }
    if (!solve_dense(xtx, xty, q, beta, work)) goto done;
    for (size_t r = 0; r < k; ++r) v[r] += beta[r + 1] * beta[r + 1];
  }
#undef DESIGN
  {
    double total = 0.0;
    for (size_t r = 0; r < k; ++r) total += v[r];
    if (!(total > 0) || !isfinite(total)) goto done;
    for (size_t r = 0; r < k; ++r) v[r] /= total;
    *ok = true;
  }
done:
  datamunge_free(xtx);
  datamunge_free(xty);
  datamunge_free(beta);
  datamunge_free(work);
  return st;
}

static datamunge_status validate(const datamunge_causal_SyntheticControlData* d, size_t min_donors) {
  const size_t k = d->predictor_count, m = d->donor_count, t = d->period_count;
  if (k == 0 || d->predictor_rows != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "synthetic_control: predictor shapes differ");
  if (m < min_donors) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "synthetic_control: too few donors");
  if (d->outcome_rows != t || d->outcome_cols != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "synthetic_control: outcome shapes differ");
  if (d->fit_count == 0 || d->treatment_period == 0 || d->treatment_period >= t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "synthetic_control: need fit periods and a treatment period inside the panel");
  for (size_t i = 0; i < d->fit_count; ++i)
    if (d->fit_periods[i] >= d->treatment_period)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "synthetic_control: fit periods must precede the treatment period");
  bool finite = true;
  for (size_t i = 0; finite && i < k; ++i) finite = isfinite(d->treated_predictors[i]);
  for (size_t i = 0; finite && i < t; ++i) finite = isfinite(d->treated_outcome[i]);
  for (size_t i = 0; finite && i < k * m; ++i) finite = isfinite(d->donor_predictors[i]);
  for (size_t i = 0; finite && i < t * m; ++i) finite = isfinite(d->donor_outcomes[i]);
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "synthetic_control: inputs must be finite");
  return DATAMUNGE_OK;
}

void datamunge_causal_SyntheticControlFit_free(datamunge_causal_SyntheticControlFit* f) {
  if (!f) return;
  datamunge_free(f->weights);
  datamunge_free(f->predictor_weights);
  datamunge_free(f->synthetic_predictors);
  datamunge_free(f->synthetic);
  datamunge_free(f->gap);
  memset(f, 0, sizeof *f);
}

void datamunge_causal_SyntheticControlPlacebos_free(datamunge_causal_SyntheticControlPlacebos* p) {
  if (!p) return;
  datamunge_causal_SyntheticControlFit_free(&p->treated);
  for (size_t i = 0; i < p->placebo_count; ++i) datamunge_causal_SyntheticControlFit_free(&p->placebos[i]);
  datamunge_free(p->placebos);
  datamunge_free(p->included);
  memset(p, 0, sizeof *p);
}

datamunge_causal_SyntheticControlOptions datamunge_causal_SyntheticControlOptions_default(void) {
  datamunge_causal_SyntheticControlOptions o = {NULL, 0, 3, 4000};
  return o;
}

/** @brief Chooses V (k values) into @p v. */
static datamunge_status choose_v(Problem* p, const datamunge_causal_SyntheticControlOptions* o, double* v) {
  const size_t k = p->k;
  if (o->predictor_weight_count) {
    bool ok = o->predictor_weight_count == k;
    double total = 0.0;
    for (size_t r = 0; ok && r < k; ++r) ok = o->predictor_weights[r] >= 0 && isfinite(o->predictor_weights[r]);
    if (ok) {
      for (size_t r = 0; r < k; ++r) total += o->predictor_weights[r];
      ok = total > 0;
    }
    if (!ok)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "synthetic_control: predictor weights must be k nonnegative values, not all 0");
    memcpy(v, o->predictor_weights, k * sizeof(double));
    return DATAMUNGE_OK;
  }
  if (k == 1) {
    v[0] = 1.0;
    return DATAMUNGE_OK;
  }
  double* starts = dalloc(2 * k);
  double* start = dalloc(k);
  if (!starts || !start) {
    datamunge_free(starts);
    datamunge_free(start);
    return oom();
  }
  for (size_t r = 0; r < k; ++r) starts[r] = 1.0 / (double)k;
  bool reg = false;
  datamunge_status st = regression_start(p, starts + k, &reg);
  const size_t start_count = reg ? 2 : 1;
  datamunge_optim_NelderMeadOptions nm = datamunge_optim_NelderMeadOptions_default();
  nm.max_iterations = o->max_iterations;
  nm.initial_simplex_scale = 0.5 / (double)k;
  nm.tolerance = 1e-12;
  const datamunge_optim_ArbitraryFunction objective = {p, v_objective};
  double best = INFINITY;
  bool chosen = false;
  for (size_t s = 0; st == DATAMUNGE_OK && s < start_count; ++s) {
    memcpy(start, starts + s * k, k * sizeof(double));
    double value = 0.0;
    st = v_objective(p, start, k, &value);
    for (size_t r = 0; st == DATAMUNGE_OK && r <= o->restarts; ++r) {
      double next = 0.0;
      st = datamunge_optim_NelderMead_optimize(&nm, &objective, start, k, &next);
      if (st != DATAMUNGE_OK) break;
      double total = 0.0;
      for (size_t i = 0; i < k; ++i) total = total + fabs(start[i]);
      for (size_t i = 0; i < k; ++i) start[i] = fabs(start[i]) / total;
      const bool stalled = value - next <= 1e-12 * (1 + fabs(value));
      value = next < value ? next : value;
      if (stalled && r > 0) break;
    }
    if (st == DATAMUNGE_OK && value < best) {
      best = value;
      memcpy(v, start, k * sizeof(double));
      chosen = true;
    }
  }
  datamunge_free(starts);
  datamunge_free(start);
  if (st == DATAMUNGE_OK && !chosen)
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "synthetic_control: no predictor-weight start had a finite fit");
  return st;
}

static datamunge_status fit_into(Problem* p, const datamunge_causal_SyntheticControlOptions* o,
                                 datamunge_causal_SyntheticControlFit* out) {
  const datamunge_causal_SyntheticControlData* d = p->data;
  const size_t k = p->k, m = p->m, periods = d->period_count;
  for (size_t r = 0; r < k; ++r) {
    double mean = d->treated_predictors[r], ss = 0;
    for (size_t j = 0; j < m; ++j) mean += d->donor_predictors[r * m + j];
    mean /= (double)(m + 1);
    ss += (d->treated_predictors[r] - mean) * (d->treated_predictors[r] - mean);
    for (size_t j = 0; j < m; ++j)
      ss += (d->donor_predictors[r * m + j] - mean) * (d->donor_predictors[r * m + j] - mean);
    const double sd = sqrt(ss / (double)m);
    if (!(sd > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "synthetic_control: a predictor is constant across units");
    p->x1[r] = d->treated_predictors[r] / sd;
    for (size_t j = 0; j < m; ++j) p->x0[r * m + j] = d->donor_predictors[r * m + j] / sd;
  }
  out->donor_count = m;
  out->predictor_count = k;
  out->period_count = periods;
  out->weights = dalloc(m);
  out->predictor_weights = dalloc(k);
  out->synthetic_predictors = dalloc(k);
  out->synthetic = dalloc(periods);
  out->gap = dalloc(periods);
  if (!out->weights || !out->predictor_weights || !out->synthetic_predictors || !out->synthetic || !out->gap)
    return oom();
  double* v = out->predictor_weights;
  DATAMUNGE_TRY(choose_v(p, o, v));
  double total = 0.0;
  for (size_t r = 0; r < k; ++r) total += v[r];
  for (size_t r = 0; r < k; ++r) v[r] = v[r] / total;
  DATAMUNGE_TRY(weights_for(p, v, out->weights));
  for (size_t r = 0; r < k; ++r) {
    double s = 0, ss = 0;
    for (size_t j = 0; j < m; ++j) {
      s += d->donor_predictors[r * m + j] * out->weights[j];
      ss += p->x0[r * m + j] * out->weights[j];
    }
    out->synthetic_predictors[r] = s;
    out->predictor_loss += v[r] * (p->x1[r] - ss) * (p->x1[r] - ss);
  }
  double pre = 0, post = 0;
  for (size_t t = 0; t < periods; ++t) {
    double s = 0;
    for (size_t j = 0; j < m; ++j) s += d->donor_outcomes[t * m + j] * out->weights[j];
    out->synthetic[t] = s;
    out->gap[t] = d->treated_outcome[t] - s;
    if (t < d->treatment_period)
      pre += out->gap[t] * out->gap[t];
    else
      post += out->gap[t] * out->gap[t];
  }
  out->fit_mspe = fit_mspe(d, out->weights, m);
  out->pre_rmspe = sqrt(pre / (double)d->treatment_period);
  out->post_rmspe = sqrt(post / (double)(periods - d->treatment_period));
  out->rmspe_ratio = out->post_rmspe / out->pre_rmspe;
  return DATAMUNGE_OK;
}

/** @brief Fits a validated panel. */
static datamunge_status fit(const datamunge_causal_SyntheticControlData* d,
                            const datamunge_causal_SyntheticControlOptions* o,
                            datamunge_causal_SyntheticControlFit* out) {
  memset(out, 0, sizeof *out);
  Problem p;
  memset(&p, 0, sizeof p);
  p.data = d;
  p.k = d->predictor_count;
  p.m = d->donor_count;
  datamunge_status st = DATAMUNGE_OK;
  if (p.k > SIZE_MAX / sizeof(double) / (p.m ? p.m : 1)) return oom();
  p.x1 = dalloc(p.k);
  p.x0 = dalloc(p.k * p.m);
  p.v = dalloc(p.k);
  p.w = dalloc(p.m);
  if (!p.x1 || !p.x0 || !p.v || !p.w)
    st = oom();
  else
    st = qp_init(&p.qp, p.m);
  if (st == DATAMUNGE_OK) st = fit_into(&p, o, out);
  problem_free(&p);
  if (st != DATAMUNGE_OK) datamunge_causal_SyntheticControlFit_free(out);
  return st;
}

datamunge_status datamunge_causal_synthetic_control(const datamunge_causal_SyntheticControlData* data,
                                                    const datamunge_causal_SyntheticControlOptions* options,
                                                    datamunge_causal_SyntheticControlFit* out) {
  memset(out, 0, sizeof *out);
  const datamunge_causal_SyntheticControlOptions o =
      options ? *options : datamunge_causal_SyntheticControlOptions_default();
  DATAMUNGE_TRY(validate(data, 2));
  return fit(data, &o, out);
}

datamunge_status datamunge_causal_synthetic_control_placebos(const datamunge_causal_SyntheticControlData* data,
                                                             const datamunge_causal_SyntheticControlOptions* options,
                                                             double max_pre_mspe_ratio,
                                                             datamunge_causal_SyntheticControlPlacebos* out) {
  memset(out, 0, sizeof *out);
  const datamunge_causal_SyntheticControlOptions o =
      options ? *options : datamunge_causal_SyntheticControlOptions_default();
  DATAMUNGE_TRY(validate(data, 3));
  if (!(max_pre_mspe_ratio > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "synthetic_control_placebos: the MSPE threshold must be positive");
  datamunge_causal_SyntheticControlPlacebos r;
  memset(&r, 0, sizeof r);
  const size_t k = data->predictor_count, m = data->donor_count, periods = data->period_count;
  datamunge_status st = fit(data, &o, &r.treated);
  double* tp = NULL;
  double* dp = NULL;
  double* to = NULL;
  double* dout = NULL;
  if (st == DATAMUNGE_OK) {
    r.placebos = (datamunge_causal_SyntheticControlFit*)datamunge_alloc(m * sizeof *r.placebos);
    r.included = (size_t*)datamunge_alloc(m * sizeof(size_t));
    tp = dalloc(k);
    dp = dalloc(k * (m - 1));
    to = dalloc(periods);
    dout = dalloc(periods * (m - 1));
    if (!r.placebos || !r.included || !tp || !dp || !to || !dout) st = oom();
  }
  const double treated_pre = r.treated.pre_rmspe * r.treated.pre_rmspe;
  size_t exceed = 0;
  for (size_t unit = 0; st == DATAMUNGE_OK && unit < m; ++unit) {
    for (size_t row = 0; row < k; ++row) {
      tp[row] = data->donor_predictors[row * m + unit];
      for (size_t j = 0, c = 0; j < m; ++j)
        if (j != unit) dp[row * (m - 1) + c++] = data->donor_predictors[row * m + j];
    }
    for (size_t t = 0; t < periods; ++t) {
      to[t] = data->donor_outcomes[t * m + unit];
      for (size_t j = 0, c = 0; j < m; ++j)
        if (j != unit) dout[t * (m - 1) + c++] = data->donor_outcomes[t * m + j];
    }
    const datamunge_causal_SyntheticControlData pd = {tp,      k,      dp,         k,
                                                      m - 1,   to,     periods,    dout,
                                                      periods, m - 1,  data->fit_periods,
                                                      data->fit_count, data->treatment_period};
    st = fit(&pd, &o, &r.placebos[unit]);
    if (st != DATAMUNGE_OK) break;
    r.placebo_count = unit + 1;
    const datamunge_causal_SyntheticControlFit* f = &r.placebos[unit];
    if (f->pre_rmspe * f->pre_rmspe <= max_pre_mspe_ratio * treated_pre) {
      r.included[r.included_count++] = unit;
      exceed += f->rmspe_ratio >= r.treated.rmspe_ratio;
    }
  }
  datamunge_free(tp);
  datamunge_free(dp);
  datamunge_free(to);
  datamunge_free(dout);
  if (st != DATAMUNGE_OK) {
    datamunge_causal_SyntheticControlPlacebos_free(&r);
    return st;
  }
  r.p_value = (double)(1 + exceed) / (double)(1 + r.included_count);
  *out = r;
  return DATAMUNGE_OK;
}
