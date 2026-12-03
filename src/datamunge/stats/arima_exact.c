/** @file arima_exact.c
 *  @brief State space form, Kalman filter, PACF reparameterization and L-BFGS fitting for exact
 *         ARIMA likelihoods (C implementation of datamunge/stats/arima_exact.h).
 */
#include <datamunge/stats/arima_exact.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/lbfgs.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

/** @brief Diffuse prior variance of the differencing states, as R's `kappa`. */
static const double kappa = 1e6;

/** @brief pi to double precision. */
static const double arima_pi = 3.141592653589793238462643383279502884;

/** @brief Allocates @p count zeroed doubles (at least one, so the result is never NULL on success).
 *  @param count Number of values.  @return The array, or NULL on overflow or allocation failure. */
static double* zeros(size_t count) {
  double* p;
  size_t  i;
  if (count > (size_t)-1 / sizeof(double)) return NULL;
  p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (!p) return NULL;
  for (i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

/** @brief Overflow-checked a * b.  @return 0 on overflow (then *out is unchanged). */
static int mul_size(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > (size_t)-1 / a) return 0;
  *out = a * b;
  return 1;
}

/** @brief Returns the out-of-memory status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "arima_exact: out of memory"); }

/** @brief ARIMA model in the state space form of R's `makeARIMA`. */
typedef struct StateSpace {
  double* phi;        /**< Expanded AR coefficients. */
  size_t  phi_size;   /**< Their number. */
  double* theta;      /**< Expanded MA coefficients. */
  size_t  theta_size; /**< Their number. */
  double* delta;      /**< Differencing coefficients: y_t = sum delta_i y_{t-i} + w_t. */
  size_t  delta_size; /**< Their number. */
  double* rvec;       /**< (1, theta_1, ...) padded with zeros to length r. */
  size_t  r;          /**< ARMA block dimension. */
  size_t  rd;         /**< Full state dimension. */
  double* initial;    /**< P_{1|0}, rd x rd row-major. */
} StateSpace;

/** @brief Releases the arrays of @p m. */
static void state_space_free(StateSpace* m) {
  datamunge_free(m->phi);
  datamunge_free(m->theta);
  datamunge_free(m->delta);
  datamunge_free(m->rvec);
  datamunge_free(m->initial);
  memset(m, 0, sizeof *m);
}

/** @brief Product of (1 + sum a_i B^i)(1 + sum b_i B^i), leading 1 omitted.
 *  @param out Receives na + nb coefficients (library-allocated).  @return Status. */
static datamunge_status multiply(const double* a, size_t na, const double* b, size_t nb, double** out) {
  double* full_a = zeros(na + 1);
  double* full_b = zeros(nb + 1);
  double* prod   = zeros(na + nb + 1);
  double* res    = zeros(na + nb);
  size_t  i, j;
  if (!full_a || !full_b || !prod || !res) {
    datamunge_free(full_a);
    datamunge_free(full_b);
    datamunge_free(prod);
    datamunge_free(res);
    return no_memory();
  }
  full_a[0] = 1;
  full_b[0] = 1;
  for (i = 0; i < na; ++i) full_a[i + 1] = a[i];
  for (i = 0; i < nb; ++i) full_b[i + 1] = b[i];
  for (i = 0; i < na + 1; ++i)
    for (j = 0; j < nb + 1; ++j) prod[i + j] += full_a[i] * full_b[j];
  for (i = 0; i < na + nb; ++i) res[i] = prod[i + 1];
  datamunge_free(full_a);
  datamunge_free(full_b);
  datamunge_free(prod);
  *out = res;
  return DATAMUNGE_OK;
}

/** @brief Places seasonal coefficients at multiples of the period, times @p sign.
 *  @param out Receives c_size * s values.  @return Status. */
static datamunge_status spread(const double* c, size_t c_size, size_t s, double sign, double** out, size_t* out_size) {
  size_t  count, i;
  double* v;
  if (!mul_size(c_size, s, &count)) return no_memory();
  v = zeros(count);
  if (!v) return no_memory();
  if (s > 0)
    for (i = 0; i < c_size; ++i) v[(i + 1) * s - 1] = sign * c[i];
  *out      = v;
  *out_size = count;
  return DATAMUNGE_OK;
}

/** @brief Validates the period and, when @p c is non-NULL, the coefficient sizes and values. */
static datamunge_status check_order(const datamunge_stats_ArimaOrder* order, const datamunge_stats_ArimaCoefficients* c) {
  const int seasonal = order->seasonal_p || order->seasonal_d || order->seasonal_q;
  size_t    i;
  if (seasonal && order->period < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arima: seasonal terms need a period of at least 2");
  if (c && (c->ar_size != order->p || c->ma_size != order->q || c->seasonal_ar_size != order->seasonal_p ||
            c->seasonal_ma_size != order->seasonal_q))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arima: coefficient lengths must match the orders");
  if (c) {
    int finite = 1;
    for (i = 0; i < c->ar_size; ++i) finite = finite && isfinite(c->ar[i]);
    for (i = 0; i < c->ma_size; ++i) finite = finite && isfinite(c->ma[i]);
    for (i = 0; i < c->seasonal_ar_size; ++i) finite = finite && isfinite(c->seasonal_ar[i]);
    for (i = 0; i < c->seasonal_ma_size; ++i) finite = finite && isfinite(c->seasonal_ma[i]);
    if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arima: coefficients must be finite");
  }
  return DATAMUNGE_OK;
}

/** @brief Whether 1 - sum phi_i B^i has all roots outside the unit circle (step-down recursion).
 *  @param stationary Receives the answer.  @return Status. */
static datamunge_status stationary(const double* phi_in, size_t size, int* stationary_out) {
  double* phi  = zeros(size);
  double* work = zeros(size);
  size_t  j, k;
  if (!phi || !work) {
    datamunge_free(phi);
    datamunge_free(work);
    return no_memory();
  }
  for (j = 0; j < size; ++j) phi[j] = phi_in[j];
  *stationary_out = 1;
  for (j = size; j-- > 0;) {
    const double a = phi[j];
    if (!(fabs(a) < 1)) {
      *stationary_out = 0;
      break;
    }
    for (k = 0; k < j; ++k) work[k] = (phi[k] + a * phi[j - k - 1]) / (1 - a * a);
    for (k = 0; k < j; ++k) phi[k] = work[k];
  }
  datamunge_free(phi);
  datamunge_free(work);
  return DATAMUNGE_OK;
}

/** @brief out = T x for a state of length rd (out must not alias x). */
static void transition(const StateSpace* m, const double* x, double* out) {
  const size_t r = m->r, d = m->delta_size;
  size_t       i;
  for (i = 0; i < r; ++i) {
    double v = i + 1 < r ? x[i + 1] : 0.0;
    if (i < m->phi_size) v += m->phi[i] * x[0];
    out[i] = v;
  }
  if (d > 0) {
    double v = x[0];
    for (i = 0; i < d; ++i) v += m->delta[i] * x[r + i];
    out[r] = v;
    for (i = r + 1; i < m->rd; ++i) out[i] = x[i - 1];
  }
}

/** @brief Scratch buffers for predict_covariance(). */
typedef struct Scratch {
  double* tp;     /**< rd x rd. */
  double* column; /**< rd. */
  double* c;      /**< rd. */
} Scratch;

/** @brief Allocates scratch for a state of dimension @p rd.  @return Status. */
static datamunge_status scratch_init(Scratch* s, size_t rd) {
  size_t rr;
  s->tp = s->column = s->c = NULL;
  if (!mul_size(rd, rd, &rr)) return no_memory();
  s->tp     = zeros(rr);
  s->column = zeros(rd);
  s->c      = zeros(rd);
  if (!s->tp || !s->column || !s->c) {
    datamunge_free(s->tp);
    datamunge_free(s->column);
    datamunge_free(s->c);
    s->tp = s->column = s->c = NULL;
    return no_memory();
  }
  return DATAMUNGE_OK;
}

/** @brief Releases @p s. */
static void scratch_free(Scratch* s) {
  datamunge_free(s->tp);
  datamunge_free(s->column);
  datamunge_free(s->c);
}

/** @brief out = T P T' + V with V the ARMA disturbance covariance R R' (out must not alias p). */
static void predict_covariance(const StateSpace* m, const double* p, double* out, Scratch* s) {
  const size_t n = m->rd;
  size_t       i, j;
  for (j = 0; j < n; ++j) {
    for (i = 0; i < n; ++i) s->column[i] = p[i * n + j];
    transition(m, s->column, s->c);
    for (i = 0; i < n; ++i) s->tp[i * n + j] = s->c[i];
  }
  for (i = 0; i < n; ++i) {
    for (j = 0; j < n; ++j) s->column[j] = s->tp[i * n + j];
    transition(m, s->column, s->c);
    for (j = 0; j < n; ++j) out[i * n + j] = s->c[j];
  }
  for (i = 0; i < m->r; ++i)
    for (j = 0; j < m->r; ++j) out[i * n + j] += m->rvec[i] * m->rvec[j];
}

/** @brief Stationary covariance of the ARMA block by doubling, Q = sum_k A^k V A'^k, into m->initial. */
static datamunge_status doubling(StateSpace* m) {
  const size_t r = m->r;
  size_t       rr, i, j, k;
  int          it;
  double *     a, *q, *aq, *aqa, *aa;
  if (!mul_size(r, r, &rr)) return no_memory();
  a   = zeros(rr);
  q   = zeros(rr);
  aq  = zeros(rr);
  aqa = zeros(rr);
  aa  = zeros(rr);
  if (!a || !q || !aq || !aqa || !aa) {
    datamunge_free(a);
    datamunge_free(q);
    datamunge_free(aq);
    datamunge_free(aqa);
    datamunge_free(aa);
    return no_memory();
  }
  for (i = 0; i < r; ++i) {
    if (i < m->phi_size) a[i * r] = m->phi[i];
    if (i + 1 < r) a[i * r + i + 1] = 1;
  }
  for (i = 0; i < r; ++i)
    for (j = 0; j < r; ++j) q[i * r + j] = m->rvec[i] * m->rvec[j];
  for (it = 0; it < 200; ++it) {
    double  change = 0, size = 0;
    double* swap;
    for (i = 0; i < rr; ++i) aq[i] = aqa[i] = aa[i] = 0.0;
    for (i = 0; i < r; ++i)
      for (k = 0; k < r; ++k) {
        const double v = a[i * r + k];
        if (v == 0) continue;
        for (j = 0; j < r; ++j) {
          aq[i * r + j] += v * q[k * r + j];
          aa[i * r + j] += v * a[k * r + j];
        }
      }
    for (i = 0; i < r; ++i)
      for (j = 0; j < r; ++j) {
        double v = 0;
        double av, qv;
        for (k = 0; k < r; ++k) v += aq[i * r + k] * a[j * r + k];
        aqa[i * r + j] = v;
        av             = fabs(v);
        change         = change < av ? av : change;
        qv             = fabs(q[i * r + j]);
        size           = size < qv ? qv : size;
      }
    for (i = 0; i < rr; ++i) q[i] += aqa[i];
    swap = a;
    a    = aa;
    aa   = swap;
    if (change <= 1e-16 * size) break;
  }
  for (i = 0; i < r; ++i)
    for (j = 0; j < r; ++j) m->initial[i * m->rd + j] = q[i * r + j];
  for (i = r; i < m->rd; ++i) m->initial[i * m->rd + i] = kappa;
  datamunge_free(a);
  datamunge_free(q);
  datamunge_free(aq);
  datamunge_free(aqa);
  datamunge_free(aa);
  return DATAMUNGE_OK;
}

/** @brief Builds the state space model and its initial covariance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a non-stationary AR part; NO_MEMORY. */
static datamunge_status build(const datamunge_stats_ArimaOrder* order, const datamunge_stats_ArimaCoefficients* c,
                              StateSpace* m) {
  datamunge_status st;
  double *         neg_ar = NULL, *sar = NULL, *ar_poly = NULL, *sma = NULL, *diff = NULL, *sdiff = NULL;
  size_t           sar_size = 0, sma_size = 0, diff_size = 0, i, rr;
  int              ok_ar = 0, ok_sar = 0;
  memset(m, 0, sizeof *m);

  /* AR: (1 - sum phi B)(1 - sum Phi B^s) = 1 - sum a B; in "leading 1 omitted" form with negated signs. */
  neg_ar = zeros(c->ar_size);
  if (!neg_ar) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < c->ar_size; ++i) neg_ar[i] = -c->ar[i];
  st = spread(c->seasonal_ar, c->seasonal_ar_size, order->period, -1, &sar, &sar_size);
  if (st) goto done;
  st = multiply(neg_ar, c->ar_size, sar, sar_size, &ar_poly);
  if (st) goto done;
  m->phi_size = c->ar_size + sar_size;
  m->phi      = ar_poly;
  ar_poly     = NULL;
  for (i = 0; i < m->phi_size; ++i) m->phi[i] = -m->phi[i];
  st = spread(c->seasonal_ma, c->seasonal_ma_size, order->period, 1, &sma, &sma_size);
  if (st) goto done;
  st = multiply(c->ma, c->ma_size, sma, sma_size, &m->theta);
  if (st) goto done;
  m->theta_size = c->ma_size + sma_size;
  st            = stationary(c->ar, c->ar_size, &ok_ar);
  if (st) goto done;
  if (ok_ar) {
    st = stationary(c->seasonal_ar, c->seasonal_ar_size, &ok_sar);
    if (st) goto done;
  }
  if (!ok_ar || !ok_sar) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arima: non-stationary AR part");
    goto done;
  }
  for (i = 0; i < order->d; ++i) {
    static const double minus_one = -1;
    double*             next      = NULL;
    st                            = multiply(diff, diff_size, &minus_one, 1, &next);
    if (st) goto done;
    datamunge_free(diff);
    diff = next;
    diff_size += 1;
  }
  sdiff = zeros(order->period);
  if (!sdiff) {
    st = no_memory();
    goto done;
  }
  if (order->period) sdiff[order->period - 1] = -1;
  for (i = 0; i < order->seasonal_d; ++i) {
    double* next = NULL;
    st           = multiply(diff, diff_size, sdiff, order->period, &next);
    if (st) goto done;
    datamunge_free(diff);
    diff = next;
    diff_size += order->period;
  }
  m->delta = zeros(diff_size);
  if (!m->delta) {
    st = no_memory();
    goto done;
  }
  m->delta_size = diff_size;
  for (i = 0; i < diff_size; ++i) m->delta[i] = -diff[i];
  m->r  = m->phi_size < m->theta_size + 1 ? m->theta_size + 1 : m->phi_size;
  m->rd = m->r + m->delta_size;
  m->rvec = zeros(m->r);
  if (!m->rvec || !mul_size(m->rd, m->rd, &rr) || !(m->initial = zeros(rr))) {
    st = no_memory();
    goto done;
  }
  m->rvec[0] = 1;
  for (i = 0; i < m->theta_size; ++i) m->rvec[i + 1] = m->theta[i];
  st = doubling(m);

done:
  datamunge_free(neg_ar);
  datamunge_free(sar);
  datamunge_free(ar_poly);
  datamunge_free(sma);
  datamunge_free(diff);
  datamunge_free(sdiff);
  if (st) state_space_free(m);
  return st;
}

/** @brief Kalman filter output. */
typedef struct FilterResult {
  double  ssq;        /**< sum v_t^2 / F_t. */
  double  sumlog;     /**< sum log F_t. */
  size_t  nu;         /**< Terms in the sums. */
  size_t  nonmissing; /**< Nonmissing observations. */
  double* residuals;  /**< Caller buffer of n values (or NULL): v_t / sqrt(F_t), NaN where missing. */
  double* state;      /**< Caller buffer of rd values (or NULL): final filtered state. */
  double* covariance; /**< Caller buffer of rd x rd values (or NULL): final filtered covariance. */
} FilterResult;

/** @brief Runs the filter of R's `ARIMA_Like`.
 *  @param y Series of @p n values (NaN missing).  @param offset Mean at each time, or NULL for 0.
 *  @param m Model.  @param out Sums; optional output buffers set by the caller.  @return Status. */
static datamunge_status filter(const double* y, size_t n_obs, const double* offset, const StateSpace* m,
                               FilterResult* out) {
  const size_t n = m->rd, r = m->r, d = m->delta_size;
  size_t       rr, t, i, j;
  double *     a, *anew, *p, *pnew, *zp;
  Scratch      s;
  out->ssq = out->sumlog = 0;
  out->nu = out->nonmissing = 0;
  if (!mul_size(n, n, &rr)) return no_memory();
  if (scratch_init(&s, n)) return no_memory();
  a    = zeros(n);
  anew = zeros(n);
  p    = zeros(rr);
  pnew = zeros(rr);
  zp   = zeros(n);
  if (!a || !anew || !p || !pnew || !zp) {
    datamunge_free(a);
    datamunge_free(anew);
    datamunge_free(p);
    datamunge_free(pnew);
    datamunge_free(zp);
    scratch_free(&s);
    return no_memory();
  }
  if (out->residuals)
    for (t = 0; t < n_obs; ++t) out->residuals[t] = NAN;
  for (t = 0; t < n_obs; ++t) {
    double  resid, gain;
    double* swap;
    transition(m, a, anew);
    if (t == 0)
      memcpy(pnew, m->initial, rr * sizeof(double));
    else
      predict_covariance(m, p, pnew, &s);
    if (!isnan(y[t])) {
      ++out->nonmissing;
      resid = y[t] - (offset ? offset[t] : 0.0) - anew[0];
      for (i = 0; i < d; ++i) resid -= m->delta[i] * anew[r + i];
      /* M = Pnew Z with Z = (1, 0, ..., 0, delta). */
      for (i = 0; i < n; ++i) {
        double v = pnew[i * n];
        for (j = 0; j < d; ++j) v += pnew[i * n + r + j] * m->delta[j];
        zp[i] = v;
      }
      gain = zp[0];
      for (j = 0; j < d; ++j) gain += m->delta[j] * zp[r + j];
      if (gain < 1e4) {
        ++out->nu;
        out->ssq += resid * resid / gain;
        out->sumlog += log(gain);
      }
      if (out->residuals) out->residuals[t] = resid / sqrt(gain);
      for (i = 0; i < n; ++i) anew[i] += zp[i] * resid / gain;
      for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j) pnew[i * n + j] -= zp[i] * zp[j] / gain;
    }
    swap = a;
    a    = anew;
    anew = swap;
    swap = p;
    p    = pnew;
    pnew = swap;
  }
  if (out->state) memcpy(out->state, a, n * sizeof(double));
  if (out->covariance) {
    if (n_obs == 0)
      for (i = 0; i < rr; ++i) out->covariance[i] = 0.0;
    else
      memcpy(out->covariance, p, rr * sizeof(double));
  }
  datamunge_free(a);
  datamunge_free(anew);
  datamunge_free(p);
  datamunge_free(pnew);
  datamunge_free(zp);
  scratch_free(&s);
  return DATAMUNGE_OK;
}

/** @brief Profile log likelihood from filter sums, following R's `arima` (-inf when undefined). */
static double profile_log_likelihood(const FilterResult* f, size_t used) {
  double s2, value, nn;
  if (f->nu == 0 || !(f->ssq > 0)) return -INFINITY;
  s2    = f->ssq / (double)f->nu;
  value = .5 * log(s2) + .5 * f->sumlog / (double)f->nu;
  nn    = (double)used;
  return -.5 * (2 * nn * value + nn + nn * log(2 * arima_pi));
}

/** @brief Maps unconstrained values to a stationary AR polynomial (R's `partrans`); @p work holds p values. */
static void partrans(const double* raw, size_t p, double* out, double* work) {
  size_t j, k;
  for (j = 0; j < p; ++j) work[j] = out[j] = tanh(raw[j]);
  for (j = 1; j < p; ++j) {
    const double a = out[j];
    for (k = 0; k < j; ++k) work[k] -= a * out[j - k - 1];
    for (k = 0; k < j; ++k) out[k] = work[k];
  }
}

/** @brief Regression part of the model: design columns, search origin and scale. */
typedef struct Regression {
  double* design; /**< n x m row-major: a column of ones for the mean, then the regressors. */
  size_t  rows;   /**< n. */
  size_t  m;      /**< Number of columns. */
  double* start;  /**< OLS start values (m). */
  double* scale;  /**< Search scale of each coefficient (m). */
} Regression;

/** @brief X beta into @p out (n values) when m > 0.  @return @p out, or NULL when there are no columns. */
static const double* regression_offset(const Regression* reg, const double* beta, double* out) {
  size_t t, j;
  if (reg->m == 0) return NULL;
  for (t = 0; t < reg->rows; ++t) {
    out[t] = 0;
    for (j = 0; j < reg->m; ++j) out[t] += reg->design[t * reg->m + j] * beta[j];
  }
  return out;
}

/** @brief z_t = x_t - sum delta_i x_{t-i} for t >= len(delta), strided input; @p out has room for the result. */
static size_t difference(const double* x, size_t n, size_t stride, const double* delta, size_t nd, double* out) {
  size_t t, i, count = 0;
  for (t = nd; t < n; ++t) {
    double v = x[t * stride];
    for (i = 0; i < nd; ++i) v -= delta[i] * x[(t - i - 1) * stride];
    out[count++] = v;
  }
  return count;
}

/** @brief OLS start values and scales from the differenced series, as R's `arima`.
 *  reg->design/rows/m must be set; start and scale are allocated here.  @return Status. */
static datamunge_status start_regression(const double* y, size_t n, Regression* reg, const double* delta, size_t nd) {
  const size_t     m = reg->m;
  size_t           nn = n > nd ? n - nd : 0, count, a, b, k, t, nrows = 0, mm, mn;
  double *         dy = NULL, *dx = NULL, *gram = NULL, *xty = NULL, *values = NULL, *vectors = NULL, *inverse = NULL;
  size_t*          rows = NULL;
  datamunge_status st   = DATAMUNGE_OK;
  double           rss, s2;
  reg->start = zeros(m);
  reg->scale = zeros(m);
  if (!reg->start || !reg->scale) return no_memory();
  for (a = 0; a < m; ++a) reg->scale[a] = 1;
  if (m == 0) return DATAMUNGE_OK;
  if (!mul_size(m, nn, &mn) || !mul_size(m, m, &mm)) return no_memory();
  dy      = zeros(nn);
  dx      = zeros(mn);
  rows    = (size_t*)datamunge_alloc((nn ? nn : 1) * sizeof(size_t));
  gram    = zeros(mm);
  xty     = zeros(m);
  values  = zeros(m);
  vectors = zeros(mm);
  inverse = zeros(mm);
  if (!dy || !dx || !rows || !gram || !xty || !values || !vectors || !inverse || nn > (size_t)-1 / sizeof(size_t)) {
    st = no_memory();
    goto done;
  }
  count = difference(y, n, 1, delta, nd, dy);
  for (a = 0; a < m; ++a) (void)difference(reg->design + a, n, m, delta, nd, dx + a * nn);
  for (t = 0; t < count; ++t)
    if (!isnan(dy[t])) rows[nrows++] = t;
  if (nrows <= m) goto done;
  for (k = 0; k < nrows; ++k) {
    t = rows[k];
    for (a = 0; a < m; ++a) {
      xty[a] += dx[a * nn + t] * dy[t];
      for (b = 0; b < m; ++b) gram[a * m + b] += dx[a * nn + t] * dx[b * nn + t];
    }
  }
  st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(gram, m, m), values,
                                            datamunge_mat_f64_of(vectors, m, m));
  if (st) goto done;
  if (!(values[m - 1] > 1e-12 * values[0])) goto done; /* regressors collinear after differencing: start at zero */
  for (k = 0; k < m; ++k)
    for (a = 0; a < m; ++a)
      for (b = 0; b < m; ++b) inverse[a * m + b] += vectors[a * m + k] * vectors[b * m + k] / values[k];
  for (a = 0; a < m; ++a)
    for (b = 0; b < m; ++b) reg->start[a] += inverse[a * m + b] * xty[b];
  rss = 0;
  for (k = 0; k < nrows; ++k) {
    double fit = 0;
    t          = rows[k];
    for (a = 0; a < m; ++a) fit += dx[a * nn + t] * reg->start[a];
    rss += (dy[t] - fit) * (dy[t] - fit);
  }
  s2 = rss / (double)(nrows - m);
  for (a = 0; a < m; ++a) {
    const double sd = sqrt(s2 * inverse[a * m + a] * (double)nrows);
    if (sd > 0 && isfinite(sd)) reg->scale[a] = sd;
  }

done:
  datamunge_free(dy);
  datamunge_free(dx);
  datamunge_free(rows);
  datamunge_free(gram);
  datamunge_free(xty);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(inverse);
  return st;
}

/** @brief Objective state for L-BFGS: negative profile log likelihood per observation in search coordinates. */
typedef struct Objective {
  const double*                     y;          /**< Series. */
  size_t                            n;          /**< Its length. */
  const datamunge_stats_ArimaOrder* order;      /**< Orders. */
  const Regression*                 regression; /**< Regression part. */
  size_t                            used;       /**< Likelihood observation count. */
  size_t                            k;          /**< Number of search coordinates. */
  double*                           coef;       /**< p + q + P + Q decoded coefficients. */
  double*                           work;       /**< Scratch for partrans (max order). */
  double*                           beta;       /**< m regression coefficients. */
  double*                           offset;     /**< n offsets. */
  double*                           z;          /**< k coordinates for the gradient. */
  double*                           g;          /**< k gradient values. */
} Objective;

/** @brief Coefficient view over a packed (ar, ma, sar, sma) array. */
static datamunge_stats_ArimaCoefficients coefficients_of(const datamunge_stats_ArimaOrder* o, const double* v) {
  datamunge_stats_ArimaCoefficients c;
  c.ar               = v;
  c.ar_size          = o->p;
  c.ma               = v + o->p;
  c.ma_size          = o->q;
  c.seasonal_ar      = v + o->p + o->q;
  c.seasonal_ar_size = o->seasonal_p;
  c.seasonal_ma      = v + o->p + o->q + o->seasonal_p;
  c.seasonal_ma_size = o->seasonal_q;
  return c;
}

/** @brief Decodes search coordinates @p x into packed coefficients @p coef and regression coefficients @p beta. */
static void decode(const Objective* o, const double* x, double* coef, double* beta) {
  const datamunge_stats_ArimaOrder* ord = o->order;
  size_t                            at = 0, i, j;
  const size_t sizes[4] = {ord->p, ord->q, ord->seasonal_p, ord->seasonal_q};
  for (i = 0; i < 4; ++i) {
    partrans(x + at, sizes[i], coef + at, o->work);
    if (i == 1 || i == 3)
      for (j = 0; j < sizes[i]; ++j) coef[at + j] = -coef[at + j];
    at += sizes[i];
  }
  for (j = 0; j < o->regression->m; ++j) beta[j] = o->regression->start[j] + o->regression->scale[j] * x[at + j];
}

/** @brief -loglik for packed coefficients and regression coefficients; @p undefined_value when the AR part
 *  is non-stationary.  @return Status (NO_MEMORY only). */
static datamunge_status negative_log_likelihood(const Objective* o, const double* coef, const double* beta,
                                                double undefined_value, double* value) {
  datamunge_stats_ArimaCoefficients c = coefficients_of(o->order, coef);
  const double*                     off = regression_offset(o->regression, beta, o->offset);
  StateSpace                        m;
  FilterResult                      f;
  datamunge_status                  st = build(o->order, &c, &m);
  if (st == DATAMUNGE_INVALID_ARGUMENT) {
    *value = undefined_value;
    return DATAMUNGE_OK;
  }
  if (st) return st;
  memset(&f, 0, sizeof f);
  st = filter(o->y, o->n, off, &m, &f);
  state_space_free(&m);
  if (st) return st;
  *value = -profile_log_likelihood(&f, o->used);
  return DATAMUNGE_OK;
}

/** @brief L-BFGS objective callback: -loglik/n, or 1e300 where undefined. */
static datamunge_status objective_evaluate(void* self, const double* x, size_t n, double* value) {
  Objective*       o = (Objective*)self;
  double           v;
  datamunge_status st;
  (void)n;
  decode(o, x, o->coef, o->beta);
  st = negative_log_likelihood(o, o->coef, o->beta, INFINITY, &v);
  if (st) return st;
  if (isfinite(v)) v = v / (double)o->used;
  *value = isfinite(v) ? v : 1e300;
  return DATAMUNGE_OK;
}

/** @brief Central-difference gradient into o->g. */
static datamunge_status objective_gradient_into(Objective* o, const double* x) {
  size_t i;
  for (i = 0; i < o->k; ++i) o->z[i] = x[i];
  for (i = 0; i < o->k; ++i) {
    const double h = 1e-5;
    double       up, down;
    o->z[i] = x[i] + h;
    DATAMUNGE_TRY(objective_evaluate(o, o->z, o->k, &up));
    o->z[i] = x[i] - h;
    DATAMUNGE_TRY(objective_evaluate(o, o->z, o->k, &down));
    o->z[i] = x[i];
    o->g[i] = (up - down) / (2 * h);
  }
  return DATAMUNGE_OK;
}

/** @brief L-BFGS gradient callback. */
static datamunge_status objective_gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Objective* o = (Objective*)self;
  (void)n;
  DATAMUNGE_TRY(objective_gradient_into(o, x));
  *out  = o->g;
  *size = o->k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_arima_likelihood(const double* y, size_t n, const datamunge_stats_ArimaOrder* order,
                                                  const datamunge_stats_ArimaCoefficients* coefficients, double mean,
                                                  datamunge_stats_ArimaLikelihood* out, double* residuals) {
  StateSpace       m;
  FilterResult     f;
  double*          offset;
  size_t           t;
  int              any_inf = 0;
  datamunge_status st;
  DATAMUNGE_TRY(check_order(order, coefficients));
  for (t = 0; t < n; ++t) any_inf = any_inf || isinf(y[t]);
  if (!isfinite(mean) || any_inf)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "arima_likelihood: values must be finite or NaN, and the mean finite");
  DATAMUNGE_TRY(build(order, coefficients, &m));
  offset = zeros(n);
  if (!offset) {
    state_space_free(&m);
    return no_memory();
  }
  for (t = 0; t < n; ++t) offset[t] = mean;
  memset(&f, 0, sizeof f);
  f.residuals = residuals;
  st          = filter(y, n, n ? offset : NULL, &m, &f);
  datamunge_free(offset);
  if (st) {
    state_space_free(&m);
    return st;
  }
  if (f.nonmissing <= m.delta_size || f.nu == 0) {
    state_space_free(&m);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arima_likelihood: too few observations");
  }
  out->observations_used = f.nonmissing - m.delta_size;
  out->log_likelihood    = profile_log_likelihood(&f, out->observations_used);
  out->sigma2            = f.ssq / (double)f.nu;
  state_space_free(&m);
  return DATAMUNGE_OK;
}

datamunge_stats_ExactArimaOptions datamunge_stats_ExactArimaOptions_default(void) {
  datamunge_stats_ExactArimaOptions o;
  memset(&o, 0, sizeof o);
  o.include_mean   = 1;
  o.max_iterations = 500;
  return o;
}

void datamunge_stats_ExactArimaFit_clear(datamunge_stats_ExactArimaFit* fit) {
  size_t i;
  if (!fit) return;
  if (fit->names)
    for (i = 0; i < fit->estimate_count; ++i) datamunge_free(fit->names[i]);
  datamunge_free(fit->names);
  datamunge_free(fit->name_sizes);
  datamunge_free(fit->ar);
  datamunge_free(fit->ma);
  datamunge_free(fit->seasonal_ar);
  datamunge_free(fit->seasonal_ma);
  datamunge_free(fit->regression);
  datamunge_free(fit->estimates);
  datamunge_free(fit->covariance);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->residuals);
  datamunge_free(fit->final_state);
  datamunge_free(fit->final_state_covariance);
  memset(fit, 0, sizeof *fit);
}

/** @brief Stores a copy of @p text as name @p i of @p fit.  @return Status. */
static datamunge_status set_name(datamunge_stats_ExactArimaFit* fit, size_t i, datamunge_text text) {
  char* s = (char*)datamunge_alloc(text.size + 1);
  if (!s) return no_memory();
  if (text.size) memcpy(s, text.data, text.size);
  s[text.size]       = '\0';
  fit->names[i]      = s;
  fit->name_sizes[i] = text.size;
  return DATAMUNGE_OK;
}

/** @brief Stores "<prefix><index>" as name @p i of @p fit.  @return Status. */
static datamunge_status set_indexed_name(datamunge_stats_ExactArimaFit* fit, size_t i, const char* prefix, size_t index) {
  char buffer[64];
  int  len = snprintf(buffer, sizeof buffer, "%s%zu", prefix, index);
  return set_name(fit, i, datamunge_text_n(buffer, (size_t)len));
}

/** @brief The body of datamunge_stats_fit_arima_exact() after @p out was zeroed. */
static datamunge_status fit_impl(const double* y, size_t n, const datamunge_stats_ExactArimaOptions* options,
                                 datamunge_stats_ExactArimaFit* fit, Regression* reg, Objective* obj, StateSpace* model0,
                                 double** scratch) {
  const datamunge_stats_ArimaOrder* order = &options->order;
  const datamunge_cmat_f64          xreg  = options->regressors;
  const size_t                      nx    = xreg.rows == 0 && xreg.cols == 0 ? 0 : xreg.cols;
  size_t                            t, j, i, c, nonmissing = 0, differencing, k, arma, m, used, at, kk, rd;
  int                               fit_mean, any_inf = 0;
  double                            largest, f0;
  double *                          x, *hessian, *step, *tvec, *values, *vectors;
  datamunge_optim_LBFGSOptions      controls;
  datamunge_optim_DifferentiableFunction table;
  datamunge_stats_ArimaCoefficients      coefs;
  StateSpace                             model;
  FilterResult                           f;
  double                                 lbfgs_value = 0;
  datamunge_status                       st;

  DATAMUNGE_TRY(check_order(order, NULL));
  for (t = 0; t < n; ++t) any_inf = any_inf || isinf(y[t]);
  if (any_inf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_arima_exact: values must be finite or NaN");
  if (nx > 0 && xreg.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_arima_exact: regressors need one row per observation");
  for (t = 0; t < xreg.rows; ++t)
    for (j = 0; j < nx; ++j)
      if (!isfinite(xreg.data[(ptrdiff_t)t * xreg.row_stride + (ptrdiff_t)j * xreg.col_stride]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_arima_exact: regressors must be finite");
  if (options->regressor_name_count != 0 && options->regressor_name_count != nx)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_arima_exact: need one name per regressor");
  fit_mean     = options->include_mean && order->d == 0 && order->seasonal_d == 0;
  m            = nx + (fit_mean ? 1 : 0);
  arma         = order->p + order->q + order->seasonal_p + order->seasonal_q;
  k            = arma + m;
  for (t = 0; t < n; ++t) nonmissing += !isnan(y[t]);
  differencing = order->d + order->seasonal_d * order->period;
  if (nonmissing <= differencing + k + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_arima_exact: too few observations for the model");
  used = nonmissing - differencing;

  /* Design: a column of ones for the mean, then the regressors. */
  reg->rows = n;
  reg->m    = m;
  {
    size_t nm;
    if (!mul_size(n, m, &nm) || !(reg->design = zeros(nm))) return no_memory();
  }
  for (t = 0; t < n; ++t) {
    c = 0;
    if (fit_mean) reg->design[t * m + c++] = 1;
    for (j = 0; j < nx; ++j)
      reg->design[t * m + c++] = xreg.data[(ptrdiff_t)t * xreg.row_stride + (ptrdiff_t)j * xreg.col_stride];
  }
  {
    double* zero_coef = zeros(arma);
    if (!zero_coef) return no_memory();
    coefs = coefficients_of(order, zero_coef);
    st    = build(order, &coefs, model0);
    datamunge_free(zero_coef);
    if (st) return st;
  }
  DATAMUNGE_TRY(start_regression(y, n, reg, model0->delta, model0->delta_size));

  /* Objective state. */
  {
    size_t maxo = order->p;
    if (maxo < order->q) maxo = order->q;
    if (maxo < order->seasonal_p) maxo = order->seasonal_p;
    if (maxo < order->seasonal_q) maxo = order->seasonal_q;
    obj->y          = y;
    obj->n          = n;
    obj->order      = order;
    obj->regression = reg;
    obj->used       = used;
    obj->k          = k;
    obj->coef       = zeros(arma);
    obj->work       = zeros(maxo);
    obj->beta       = zeros(m);
    obj->offset     = zeros(n);
    obj->z          = zeros(k);
    obj->g          = zeros(k);
    if (!obj->coef || !obj->work || !obj->beta || !obj->offset || !obj->z || !obj->g) return no_memory();
  }
  x = scratch[0] = zeros(k);
  if (!x) return no_memory();
  controls                = datamunge_optim_LBFGSOptions_default();
  controls.max_iterations = options->max_iterations;
  controls.tolerance      = 1e-9;
  table.self              = obj;
  table.evaluate          = objective_evaluate;
  table.gradient          = objective_gradient;
  DATAMUNGE_TRY(datamunge_optim_LBFGS_optimize(&controls, &table, x, k, &lbfgs_value));
  DATAMUNGE_TRY(objective_gradient_into(obj, x));
  largest = 0;
  for (i = 0; i < k; ++i) {
    const double v = fabs(obj->g[i]);
    largest        = largest < v ? v : largest;
  }

  /* Estimates and names. */
  fit->order = *order;
  if (!(fit->ar = zeros(order->p)) || !(fit->ma = zeros(order->q)) || !(fit->seasonal_ar = zeros(order->seasonal_p)) ||
      !(fit->seasonal_ma = zeros(order->seasonal_q)) || !(fit->estimates = zeros(k)) ||
      !(fit->regression = zeros(nx)))
    return no_memory();
  decode(obj, x, obj->coef, obj->beta);
  at = 0;
  for (i = 0; i < order->p; ++i) fit->ar[i] = obj->coef[at++];
  for (i = 0; i < order->q; ++i) fit->ma[i] = obj->coef[at++];
  for (i = 0; i < order->seasonal_p; ++i) fit->seasonal_ar[i] = obj->coef[at++];
  for (i = 0; i < order->seasonal_q; ++i) fit->seasonal_ma[i] = obj->coef[at++];
  fit->mean            = fit_mean ? obj->beta[0] : 0.0;
  fit->regression_size = nx;
  for (j = 0; j < nx; ++j) fit->regression[j] = obj->beta[j + (fit_mean ? 1 : 0)];
  fit->converged = largest <= 1e-4;
  for (i = 0; i < arma; ++i) fit->estimates[i] = obj->coef[i];
  for (j = 0; j < m; ++j) fit->estimates[arma + j] = obj->beta[j];
  fit->estimate_count = k;
  fit->names          = (char**)datamunge_alloc((k ? k : 1) * sizeof(char*));
  fit->name_sizes     = (size_t*)datamunge_alloc((k ? k : 1) * sizeof(size_t));
  if (!fit->names || !fit->name_sizes || k > (size_t)-1 / sizeof(char*)) {
    fit->estimate_count = 0;
    return no_memory();
  }
  for (i = 0; i < k; ++i) fit->names[i] = NULL;
  at = 0;
  for (i = 1; i <= order->p; ++i) DATAMUNGE_TRY(set_indexed_name(fit, at++, "ar", i));
  for (i = 1; i <= order->q; ++i) DATAMUNGE_TRY(set_indexed_name(fit, at++, "ma", i));
  for (i = 1; i <= order->seasonal_p; ++i) DATAMUNGE_TRY(set_indexed_name(fit, at++, "sar", i));
  for (i = 1; i <= order->seasonal_q; ++i) DATAMUNGE_TRY(set_indexed_name(fit, at++, "sma", i));
  if (fit_mean) DATAMUNGE_TRY(set_name(fit, at++, datamunge_text_of("intercept")));
  for (j = 0; j < nx; ++j) {
    if (options->regressor_name_count == 0)
      DATAMUNGE_TRY(set_indexed_name(fit, at++, "x", j + 1));
    else
      DATAMUNGE_TRY(set_name(fit, at++, options->regressor_names[j]));
  }

  /* Final filter at the estimate. */
  coefs = coefficients_of(order, obj->coef);
  DATAMUNGE_TRY(build(order, &coefs, &model));
  rd = model.rd;
  if (!mul_size(rd, rd, &kk) || !(fit->residuals = zeros(n)) || !(fit->final_state = zeros(rd)) ||
      !(fit->final_state_covariance = zeros(kk))) {
    state_space_free(&model);
    return no_memory();
  }
  fit->residual_count = n;
  fit->state_size     = rd;
  memset(&f, 0, sizeof f);
  f.residuals  = fit->residuals;
  f.state      = fit->final_state;
  f.covariance = fit->final_state_covariance;
  st           = filter(y, n, regression_offset(reg, obj->beta, obj->offset), &model, &f);
  state_space_free(&model);
  if (st) return st;
  fit->observations_used = used;
  fit->log_likelihood    = profile_log_likelihood(&f, used);
  fit->sigma2            = f.ssq / (double)f.nu;
  fit->aic               = -2 * fit->log_likelihood + 2 * (double)(k + 1);

  /* Observed information on the original scale by central differences of -loglik. */
  if (!mul_size(k, k, &kk)) return no_memory();
  hessian = scratch[1] = zeros(kk);
  step = scratch[2] = zeros(k);
  tvec = scratch[3] = zeros(k);
  values = scratch[4] = zeros(k);
  vectors = scratch[5] = zeros(kk);
  if (!hessian || !step || !tvec || !values || !vectors || !(fit->covariance = zeros(kk)) ||
      !(fit->standard_errors = zeros(k)))
    return no_memory();
  for (i = 0; i < k; ++i) step[i] = 1e-4;
  for (j = 0; j < m; ++j) step[arma + j] = 1e-4 * reg->scale[j];
  DATAMUNGE_TRY(negative_log_likelihood(obj, fit->estimates, fit->estimates + arma, NAN, &f0));
  for (i = 0; i < k; ++i)
    for (j = i; j < k; ++j) {
      double value;
      memcpy(tvec, fit->estimates, k * sizeof(double));
      if (i == j) {
        double up, down;
        tvec[i] += step[i];
        DATAMUNGE_TRY(negative_log_likelihood(obj, tvec, tvec + arma, NAN, &up));
        tvec[i] -= 2 * step[i];
        DATAMUNGE_TRY(negative_log_likelihood(obj, tvec, tvec + arma, NAN, &down));
        value = (up - 2 * f0 + down) / (step[i] * step[i]);
      } else {
        static const double signs[2] = {1.0, -1.0};
        double              s[4];
        int                 idx = 0, sa, sb;
        for (sa = 0; sa < 2; ++sa)
          for (sb = 0; sb < 2; ++sb) {
            memcpy(tvec, fit->estimates, k * sizeof(double));
            tvec[i] += signs[sa] * step[i];
            tvec[j] += signs[sb] * step[j];
            DATAMUNGE_TRY(negative_log_likelihood(obj, tvec, tvec + arma, NAN, &s[idx]));
            ++idx;
          }
        value = (s[0] - s[1] - s[2] + s[3]) / (4 * step[i] * step[j]);
      }
      hessian[i * k + j] = hessian[j * k + i] = value;
    }
  for (i = 0; i < k; ++i) fit->standard_errors[i] = NAN;
  if (k > 0) {
    int finite = 1;
    for (i = 0; i < kk; ++i) finite = finite && isfinite(hessian[i]);
    if (finite) {
      size_t e;
      DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(hessian, k, k), values,
                                                         datamunge_mat_f64_of(vectors, k, k)));
      if (values[k - 1] > 0) {
        for (e = 0; e < k; ++e)
          for (i = 0; i < k; ++i)
            for (j = 0; j < k; ++j) fit->covariance[i * k + j] += vectors[i * k + e] * vectors[j * k + e] / values[e];
        for (i = 0; i < k; ++i) fit->standard_errors[i] = sqrt(fit->covariance[i * k + i]);
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_arima_exact(const double* y, size_t n, const datamunge_stats_ExactArimaOptions* options,
                                                 datamunge_stats_ExactArimaFit* out) {
  Regression       reg;
  Objective        obj;
  StateSpace       model0;
  double*          scratch[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
  datamunge_status st;
  size_t           i;
  memset(out, 0, sizeof *out);
  memset(&reg, 0, sizeof reg);
  memset(&obj, 0, sizeof obj);
  memset(&model0, 0, sizeof model0);
  st = fit_impl(y, n, options, out, &reg, &obj, &model0, scratch);
  datamunge_free(reg.design);
  datamunge_free(reg.start);
  datamunge_free(reg.scale);
  datamunge_free(obj.coef);
  datamunge_free(obj.work);
  datamunge_free(obj.beta);
  datamunge_free(obj.offset);
  datamunge_free(obj.z);
  datamunge_free(obj.g);
  state_space_free(&model0);
  for (i = 0; i < 6; ++i) datamunge_free(scratch[i]);
  if (st) datamunge_stats_ExactArimaFit_clear(out);
  return st;
}

datamunge_stats_ExactArimaState datamunge_stats_ExactArimaFit_state(const datamunge_stats_ExactArimaFit* fit) {
  datamunge_stats_ExactArimaState s;
  s.order                         = fit->order;
  s.coefficients.ar               = fit->ar;
  s.coefficients.ar_size          = fit->order.p;
  s.coefficients.ma               = fit->ma;
  s.coefficients.ma_size          = fit->order.q;
  s.coefficients.seasonal_ar      = fit->seasonal_ar;
  s.coefficients.seasonal_ar_size = fit->order.seasonal_p;
  s.coefficients.seasonal_ma      = fit->seasonal_ma;
  s.coefficients.seasonal_ma_size = fit->order.seasonal_q;
  s.mean                          = fit->mean;
  s.regression                    = fit->regression;
  s.regression_size               = fit->regression_size;
  s.sigma2                        = fit->sigma2;
  s.final_state                   = fit->final_state;
  s.final_state_size              = fit->state_size;
  s.final_state_covariance        = datamunge_cmat_f64_of(fit->final_state_covariance, fit->state_size, fit->state_size);
  return s;
}

datamunge_status datamunge_stats_forecast_arima_exact(const datamunge_stats_ExactArimaState* state, size_t horizon,
                                                      datamunge_cmat_f64 future_regressors, double* mean,
                                                      double* standard_error) {
  StateSpace         model;
  Scratch            s;
  const datamunge_cmat_f64 cov = state->final_state_covariance;
  size_t             nx = state->regression_size, r, d, n, rr, h, i, j;
  double *           a, *anew, *p, *pnew, *swap;
  DATAMUNGE_TRY(build(&state->order, &state->coefficients, &model));
  if (state->final_state_size != model.rd || cov.rows != model.rd || cov.cols != model.rd) {
    state_space_free(&model);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_arima_exact: fit has no filter state");
  }
  if (nx > 0 && (future_regressors.rows != horizon || future_regressors.cols != nx)) {
    state_space_free(&model);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "forecast_arima_exact: need horizon rows of future regressors, one column each");
  }
  r = model.r;
  d = model.delta_size;
  n = model.rd;
  rr = n * n;
  a    = zeros(n);
  anew = zeros(n);
  p    = zeros(rr);
  pnew = zeros(rr);
  if (!a || !anew || !p || !pnew || scratch_init(&s, n)) {
    datamunge_free(a);
    datamunge_free(anew);
    datamunge_free(p);
    datamunge_free(pnew);
    state_space_free(&model);
    return no_memory();
  }
  for (i = 0; i < n; ++i) a[i] = state->final_state[i];
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) p[i * n + j] = cov.data[(ptrdiff_t)i * cov.row_stride + (ptrdiff_t)j * cov.col_stride];
  for (h = 0; h < horizon; ++h) {
    double mu, var;
    transition(&model, a, anew);
    predict_covariance(&model, p, pnew, &s);
    swap = a;
    a    = anew;
    anew = swap;
    swap = p;
    p    = pnew;
    pnew = swap;
    mu   = a[0];
    var  = p[0];
    for (i = 0; i < d; ++i) {
      mu += model.delta[i] * a[r + i];
      var += 2 * model.delta[i] * p[r + i];
      for (j = 0; j < d; ++j) var += model.delta[i] * model.delta[j] * p[(r + i) * n + r + j];
    }
    mu += state->mean;
    for (j = 0; j < nx; ++j)
      mu += future_regressors.data[(ptrdiff_t)h * future_regressors.row_stride +
                                   (ptrdiff_t)j * future_regressors.col_stride] *
            state->regression[j];
    mean[h]           = mu;
    standard_error[h] = sqrt(state->sigma2 * var);
  }
  datamunge_free(a);
  datamunge_free(anew);
  datamunge_free(p);
  datamunge_free(pnew);
  scratch_free(&s);
  state_space_free(&model);
  return DATAMUNGE_OK;
}
