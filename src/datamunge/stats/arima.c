/** @file arima.c
 *  @brief Seasonal ARIMA: differencing, lag-polynomial expansion, CSS fitting by differential
 *         evolution, forecasting and psi-weights (arima.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/differential_evolution.h>
#include <datamunge/stats/arima.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief A zeroed array of @p n doubles (a one-element block for n == 0); NULL on failure. */
static double* arima_zeros(size_t n) {
  if (n > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_calloc(n ? n : 1, sizeof(double));
}

/** @brief out = a * b (lengths na, nb; out has na + nb - 1 values), summed i-major. */
static void arima_convolve(const double* a, size_t na, const double* b, size_t nb, double* out) {
  size_t i, j;
  for (i = 0; i < na + nb - 1; ++i) out[i] = 0.0;
  for (i = 0; i < na; ++i)
    for (j = 0; j < nb; ++j) out[i + j] += a[i] * b[j];
}

/** @brief Lag-polynomial scratch for given orders. */
typedef struct arima_polys {
  size_t  p, P, q, Q, s;
  double *ar, *sar, *ma, *sma; /**< Factor polynomials (p+1, Ps+1, q+1, Qs+1). */
  double *ar_poly, *ma_poly;   /**< Products (p+Ps+1, q+Qs+1). */
} arima_polys;

static void arima_polys_free(arima_polys* t) {
  datamunge_free(t->ar);
  datamunge_free(t->sar);
  datamunge_free(t->ma);
  datamunge_free(t->sma);
  datamunge_free(t->ar_poly);
  datamunge_free(t->ma_poly);
}

static datamunge_status arima_polys_init(arima_polys* t, size_t p, size_t P, size_t q, size_t Q, size_t s) {
  memset(t, 0, sizeof *t);
  t->p = p, t->P = P, t->q = q, t->Q = Q, t->s = s;
  t->ar      = arima_zeros(p + 1);
  t->sar     = arima_zeros(P * s + 1);
  t->ma      = arima_zeros(q + 1);
  t->sma     = arima_zeros(Q * s + 1);
  t->ar_poly = arima_zeros(p + P * s + 1);
  t->ma_poly = arima_zeros(q + Q * s + 1);
  if (!t->ar || !t->sar || !t->ma || !t->sma || !t->ar_poly || !t->ma_poly) {
    arima_polys_free(t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Expands (1 - phi B ...)(1 - Phi B^s ...) and (1 + theta B ...)(1 + Theta B^s ...) for the
 *         parameter layout (phi, Phi, theta, Theta). */
static void arima_polys_expand(arima_polys* t, const double* params) {
  const double* phi    = params;
  const double* sphi   = phi + t->p;
  const double* theta  = sphi + t->P;
  const double* stheta = theta + t->q;
  size_t        i;
  for (i = 0; i < t->P * t->s + 1; ++i) t->sar[i] = 0.0;
  for (i = 0; i < t->Q * t->s + 1; ++i) t->sma[i] = 0.0;
  t->ar[0] = t->sar[0] = t->ma[0] = t->sma[0] = 1.0;
  for (i = 0; i < t->p; ++i) t->ar[i + 1] = -phi[i];
  for (i = 0; i < t->P; ++i) t->sar[(i + 1) * t->s] = -sphi[i];
  for (i = 0; i < t->q; ++i) t->ma[i + 1] = theta[i];
  for (i = 0; i < t->Q; ++i) t->sma[(i + 1) * t->s] = stheta[i];
  arima_convolve(t->ar, t->p + 1, t->sar, t->P * t->s + 1, t->ar_poly);
  arima_convolve(t->ma, t->q + 1, t->sma, t->Q * t->s + 1, t->ma_poly);
}

/** @brief CSS residuals of w (m values) for AR regression -ar_poly[1..] and MA ma_poly[1..];
 *         returns the sum of squares. */
static double arima_css(const double* w, size_t m, const double* ar_poly, size_t P, const double* ma_poly, size_t Q,
                        double mean, double* residuals) {
  double sse = 0.0;
  size_t t, i, j;
  for (t = 0; t < m; ++t) residuals[t] = 0.0;
  for (t = P; t < m; ++t) {
    double pred = 0.0, e;
    for (i = 0; i < P; ++i) pred += -ar_poly[i + 1] * (w[t - 1 - i] - mean);
    for (j = 0; j < Q; ++j) {
      if (j + 1 > t) continue;
      pred += ma_poly[j + 1] * residuals[t - 1 - j];
    }
    e            = (w[t] - mean) - pred;
    residuals[t] = e;
    sse += e * e;
  }
  return sse;
}

/** @brief The CSS objective state. */
typedef struct arima_objective {
  const double* w;
  size_t        m;
  int           mean_free;
  arima_polys   polys;
  double*       residuals;
} arima_objective;

static datamunge_status arima_evaluate(void* self, const double* x, size_t n, double* value) {
  arima_objective*   o = (arima_objective*)self;
  const arima_polys* t = &o->polys;
  const double       mean = o->mean_free ? x[n - 1] : 0.0;
  double             sse;
  arima_polys_expand(&o->polys, x);
  sse    = arima_css(o->w, o->m, t->ar_poly, t->p + t->P * t->s, t->ma_poly, t->q + t->Q * t->s, mean, o->residuals);
  *value = isfinite(sse) ? sse : DBL_MAX / 4.0;
  return DATAMUNGE_OK;
}

datamunge_stats_ARIMAOptions datamunge_stats_ARIMAOptions_default(void) {
  datamunge_stats_ARIMAOptions o;
  memset(&o, 0, sizeof o);
  o.include_mean       = 1;
  o.de_population_size = 60;
  o.de_max_generations = 400;
  o.coefficient_bound  = 1.5;
  o.seed               = 42;
  return o;
}

void datamunge_stats_ARIMA_clear(datamunge_stats_ARIMA* m) {
  if (!m) return;
  datamunge_free(m->phi);
  datamunge_free(m->theta);
  datamunge_free(m->seasonal_phi);
  datamunge_free(m->seasonal_theta);
  datamunge_free(m->fitted);
  datamunge_free(m->residuals);
  datamunge_free(m->combined_ar);
  datamunge_free(m->combined_ma);
  datamunge_free(m->w);
  datamunge_free(m->w_residuals);
  datamunge_free(m->full_ar_regression);
  datamunge_free(m->full_ma_regression);
  datamunge_free(m->regular_diff_tail);
  datamunge_free(m->seasonal_diff_tail);
  memset(m, 0, sizeof *m);
}

/** @brief (1 - B^lag)^order by the binomial theorem into out (order * lag + 1 values). */
static void arima_diff_poly(size_t order, size_t lag, double* out) {
  double coeff = 1.0;
  size_t k;
  for (k = 0; k < order * lag + 1; ++k) out[k] = 0.0;
  out[0] = 1.0;
  for (k = 1; k <= order; ++k) {
    coeff          = coeff * (double)(order - k + 1) / (double)k * -1.0;
    out[k * lag] = coeff;
  }
}

/** @brief Differencing, the DE search and the derived statistics (m is zeroed and filled). */
static datamunge_status arima_fit(const double* y, size_t n, const datamunge_stats_ARIMAOptions* o,
                                  datamunge_stats_ARIMA* m) {
  const size_t    s = o->seasonal_period;
  size_t          len = n, k, i, t, ar_order, ma_order, n_params, lead, sl, dl, dpl, ddl;
  int             mean_free;
  double *        best = NULL, *lower = NULL, *upper = NULL, *dpoly = NULL, *spoly = NULL, *tmp = NULL, *full = NULL;
  arima_objective obj;
  datamunge_status st = DATAMUNGE_OK;
  double          sse;

  memset(&obj.polys, 0, sizeof obj.polys);
  obj.residuals = NULL;
  m->options    = *o;
  m->n          = n;
  if ((o->seasonal_p || o->seasonal_d || o->seasonal_q) && s == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ARIMA: seasonal_period must be nonzero when a seasonal order is given");
  if (o->seasonal_d && o->seasonal_d > SIZE_MAX / s) return datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
  m->w                  = arima_zeros(n);
  m->regular_diff_tail  = arima_zeros(o->d);
  m->seasonal_diff_tail = arima_zeros(o->seasonal_d * s);
  if (!m->w || !m->regular_diff_tail || !m->seasonal_diff_tail)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
  if (n) memcpy(m->w, y, n * sizeof(double));
  for (k = 0; k < o->d; ++k) {
    if (len == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ARIMA: series too short for the requested differencing order");
    m->regular_diff_tail[k] = m->w[len - 1];
    for (i = 0; i + 1 < len; ++i) m->w[i] = m->w[i + 1] - m->w[i];
    --len;
  }
  for (k = 0; k < o->seasonal_d; ++k) {
    if (len < s)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "ARIMA: series too short for the requested seasonal differencing order");
    memcpy(m->seasonal_diff_tail + k * s, m->w + (len - s), s * sizeof(double));
    for (i = 0; i + s < len; ++i) m->w[i] = m->w[i + s] - m->w[i];
    len -= s;
  }
  m->w_size = len;

  ar_order = o->p + o->seasonal_p * s;
  ma_order = o->q + o->seasonal_q * s;
  if (len <= ar_order)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ARIMA: not enough observations (after differencing) for the requested AR order");

  mean_free = o->include_mean && o->d == 0 && o->seasonal_d == 0;
  n_params  = o->p + o->seasonal_p + o->q + o->seasonal_q + (mean_free ? 1 : 0);
  best      = arima_zeros(n_params);
  lower     = arima_zeros(n_params);
  upper     = arima_zeros(n_params);
  m->w_residuals = arima_zeros(len);
  if (!best || !lower || !upper || !m->w_residuals) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
    goto done;
  }
  st = arima_polys_init(&obj.polys, o->p, o->seasonal_p, o->q, o->seasonal_q, s);
  if (st != DATAMUNGE_OK) goto done;
  if (mean_free) {
    double w_mean = 0.0;
    for (i = 0; i < len; ++i) w_mean += m->w[i];
    w_mean /= (double)len;
    best[n_params - 1] = w_mean;
  }
  if (n_params > 0) {
    datamunge_optim_DEOptions         de = datamunge_optim_DEOptions_default();
    datamunge_optim_ArbitraryFunction f;
    double                            value = 0.0;
    for (i = 0; i < n_params - (mean_free ? 1 : 0); ++i) {
      lower[i] = -o->coefficient_bound;
      upper[i] = o->coefficient_bound;
    }
    if (mean_free) {
      double w_mean = 0.0, w_var = 0.0, sd, spread;
      for (i = 0; i < len; ++i) w_mean += m->w[i];
      w_mean /= (double)len;
      for (i = 0; i < len; ++i) w_var += (m->w[i] - w_mean) * (m->w[i] - w_mean);
      w_var /= (double)len;
      sd                  = sqrt(w_var);
      spread              = 4.0 * (sd < 1e-6 ? 1e-6 : sd);
      lower[n_params - 1] = w_mean - spread;
      upper[n_params - 1] = w_mean + spread;
    }
    obj.w         = m->w;
    obj.m         = len;
    obj.mean_free = mean_free;
    obj.residuals = arima_zeros(len);
    if (!obj.residuals) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
      goto done;
    }
    f.self             = &obj;
    f.evaluate         = &arima_evaluate;
    de.population_size = o->de_population_size;
    de.max_generations = o->de_max_generations;
    de.seed            = o->seed;
    st = datamunge_optim_DifferentialEvolution_optimize(&de, &f, best, n_params, lower, n_params, upper, n_params,
                                                        &value);
    if (st != DATAMUNGE_OK) goto done;
  }

  m->phi            = arima_zeros(o->p);
  m->seasonal_phi   = arima_zeros(o->seasonal_p);
  m->theta          = arima_zeros(o->q);
  m->seasonal_theta = arima_zeros(o->seasonal_q);
  m->combined_ar    = arima_zeros(ar_order);
  m->combined_ma    = arima_zeros(ma_order);
  m->full_ma_regression = arima_zeros(ma_order);
  m->fitted         = arima_zeros(n);
  m->residuals      = arima_zeros(n);
  if (!m->phi || !m->seasonal_phi || !m->theta || !m->seasonal_theta || !m->combined_ar || !m->combined_ma ||
      !m->full_ma_regression || !m->fitted || !m->residuals) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
    goto done;
  }
  k = 0;
  if (o->p) memcpy(m->phi, best + k, o->p * sizeof(double));
  k += o->p;
  if (o->seasonal_p) memcpy(m->seasonal_phi, best + k, o->seasonal_p * sizeof(double));
  k += o->seasonal_p;
  if (o->q) memcpy(m->theta, best + k, o->q * sizeof(double));
  k += o->q;
  if (o->seasonal_q) memcpy(m->seasonal_theta, best + k, o->seasonal_q * sizeof(double));
  k += o->seasonal_q;
  m->mean = mean_free ? best[k] : 0.0;

  arima_polys_expand(&obj.polys, best);
  m->combined_ar_size = ar_order;
  m->combined_ma_size = ma_order;
  for (i = 0; i < ar_order; ++i) m->combined_ar[i] = -obj.polys.ar_poly[i + 1];
  for (i = 0; i < ma_order; ++i) m->combined_ma[i] = obj.polys.ma_poly[i + 1];

  sse       = arima_css(m->w, len, obj.polys.ar_poly, ar_order, obj.polys.ma_poly, ma_order, m->mean, m->w_residuals);
  m->n_used = len - ar_order;
  m->sigma2 = sse / (double)m->n_used;
  {
    const double two_pi   = 6.283185307179586476925286766559;
    const double k_params = (double)(n_params + 1);
    m->log_likelihood     = -0.5 * (double)m->n_used * (log(two_pi) + log(m->sigma2) + 1.0);
    m->aic                = -2.0 * m->log_likelihood + 2.0 * k_params;
    m->bic                = -2.0 * m->log_likelihood + log((double)m->n_used) * k_params;
  }

  /* full AR polynomial = ar_poly * (1 - B)^d * (1 - B^s')^D with s' = s or 1. */
  sl  = s == 0 ? 1 : s;
  dl  = o->d + 1;
  dpl = o->seasonal_d * sl + 1;
  ddl = ar_order + 1 + dl - 1;
  dpoly = arima_zeros(dl);
  spoly = arima_zeros(dpl);
  tmp   = arima_zeros(ddl);
  full  = arima_zeros(ddl + dpl - 1);
  if (!dpoly || !spoly || !tmp || !full) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
    goto done;
  }
  arima_diff_poly(o->d, 1, dpoly);
  arima_diff_poly(o->seasonal_d, sl, spoly);
  arima_convolve(obj.polys.ar_poly, ar_order + 1, dpoly, dl, tmp);
  arima_convolve(tmp, ddl, spoly, dpl, full);
  m->full_ar_size       = ddl + dpl - 2;
  m->full_ar_regression = arima_zeros(m->full_ar_size);
  if (!m->full_ar_regression) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "ARIMA: out of memory");
    goto done;
  }
  for (i = 0; i < m->full_ar_size; ++i) m->full_ar_regression[i] = -full[i + 1];
  if (ma_order) memcpy(m->full_ma_regression, m->combined_ma, ma_order * sizeof(double));

  lead = o->d + o->seasonal_d * s;
  for (t = 0; t < n; ++t) {
    if (t < lead + ar_order) {
      m->fitted[t]    = y[t];
      m->residuals[t] = 0.0;
    } else {
      const double e  = m->w_residuals[t - lead];
      m->residuals[t] = e;
      m->fitted[t]    = y[t] - e;
    }
  }
done:
  datamunge_free(best);
  datamunge_free(lower);
  datamunge_free(upper);
  datamunge_free(obj.residuals);
  datamunge_free(dpoly);
  datamunge_free(spoly);
  datamunge_free(tmp);
  datamunge_free(full);
  arima_polys_free(&obj.polys);
  return st;
}

datamunge_status datamunge_stats_ARIMA_fit(const double* y, size_t n, const datamunge_stats_ARIMAOptions* options,
                                           datamunge_stats_ARIMA* out) {
  datamunge_stats_ARIMA  m;
  datamunge_status       st;
  memset(&m, 0, sizeof m);
  st = arima_fit(y, n, options, &m);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_ARIMA_clear(&m);
    return st;
  }
  *out = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ARIMA_forecast(const datamunge_stats_ARIMA* model, size_t horizon, double* out) {
  const size_t  m = model->w_size, P = model->combined_ar_size, Q = model->combined_ma_size;
  const size_t  s = model->options.seasonal_period;
  const double  mean = model->mean;
  size_t        k, i, j, step;
  for (k = 0; k < horizon; ++k) {
    double pred = 0.0;
    for (i = 0; i < P; ++i) {
      const size_t back = i + 1;
      double       wv;
      if (back <= k)
        wv = out[k - back] - mean;
      else if (back - k <= m)
        wv = model->w[m - (back - k)] - mean;
      else
        wv = 0.0;
      pred += model->combined_ar[i] * wv;
    }
    for (j = 0; j < Q; ++j) {
      const size_t back = j + 1;
      if (back <= k) continue;
      if (back - k <= m) pred += model->combined_ma[j] * model->w_residuals[m - (back - k)];
    }
    out[k] = pred + mean;
  }
  /* Undo each difference in place: x_i = delta_i + (i < lag ? tail : x_{i - lag}). */
  for (step = model->options.seasonal_d; step-- > 0;) {
    const double* tail = model->seasonal_diff_tail + step * s;
    for (i = 0; i < horizon; ++i) out[i] = out[i] + (i < s ? tail[i] : out[i - s]);
  }
  for (step = model->options.d; step-- > 0;)
    for (i = 0; i < horizon; ++i) out[i] = out[i] + (i < 1 ? model->regular_diff_tail[step] : out[i - 1]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ARIMA_psi_weights(const datamunge_stats_ARIMA* model, size_t count, double* out) {
  size_t i, j;
  for (j = 0; j < count; ++j) out[j] = 0.0;
  if (count > 0) out[0] = 1.0;
  for (j = 1; j < count; ++j) {
    double val = 0.0;
    for (i = 0; i < model->full_ar_size && i < j; ++i) val += model->full_ar_regression[i] * out[j - 1 - i];
    if (j - 1 < model->combined_ma_size) val += model->full_ma_regression[j - 1];
    out[j] = val;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ARIMA_forecast_with_intervals(const datamunge_stats_ARIMA* model, size_t horizon,
                                                               double* point, double* se) {
  double cumulative = 0.0;
  size_t h;
  DATAMUNGE_TRY(datamunge_stats_ARIMA_forecast(model, horizon, point));
  DATAMUNGE_TRY(datamunge_stats_ARIMA_psi_weights(model, horizon, se));
  for (h = 0; h < horizon; ++h) {
    cumulative += se[h] * se[h];
    se[h] = sqrt(model->sigma2 * cumulative);
  }
  return DATAMUNGE_OK;
}
