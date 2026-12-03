/** @file polychoric.c
 *  @brief Genz bivariate normal CDF, cell probabilities with analytic derivatives, Fisher scoring and tests. */
#include <datamunge/stats/polychoric.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const double PI = 3.141592653589793238462643383279502884;
static const double SQRT2 = 1.414213562373095048801688724209698079;
static const double MAX_RHO = 0.9999;

static void* alloc_n(size_t count, size_t size) {
  if (size != 0 && count > SIZE_MAX / size) return NULL;
  return datamunge_calloc(count == 0 ? 1 : count, size);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "polychoric_correlation: out of memory");
}

/* libstdc++-compatible clamp: min(max(v, lo), hi). */
static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static double phi_cdf(double x) { return 0.5 * erfc(-x / SQRT2); }

static double phi_pdf(double x) { return isinf(x) ? 0.0 : exp(-0.5 * x * x) / sqrt(2 * PI); }

static const double W6[3] = {0.1713244923791705, 0.3607615730481384, 0.4679139345726904};
static const double X6[3] = {0.9324695142031522, 0.6612093864662647, 0.2386191860831970};
static const double W12[6] = {.04717533638651177, 0.1069393259953183, 0.1600783285433464,
                              0.2031674267230659,  0.2334925365383547, 0.2491470458134029};
static const double X12[6] = {0.9815606342467191, 0.9041172563704750, 0.7699026741943050,
                              0.5873179542866171, 0.3678314989981802, 0.1252334085114692};
static const double W20[10] = {.01761400713915212, .04060142980038694, .06267204833410906, .08327674157670475,
                               0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.1420961093183821,
                               0.1491729864726037, 0.1527533871307259};
static const double X20[10] = {0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188,
                               0.7463319064601508, 0.6360536807265150, 0.5108670019508271, 0.3737060887154196,
                               0.2277858511416451, 0.07652652113349733};

/* Genz's BVNU: P(X > h, Y > k) with correlation r. */
static double bvnu(double h, double k, double r) {
  if (h == INFINITY || k == INFINITY) return 0.0;
  if (h == -INFINITY) return k == -INFINITY ? 1.0 : phi_cdf(-k);
  if (k == -INFINITY) return phi_cdf(-h);
  if (r == 0) return phi_cdf(-h) * phi_cdf(-k);
  const double *w, *x;
  size_t m;
  if (fabs(r) < 0.3)
    w = W6, x = X6, m = 3;
  else if (fabs(r) < 0.75)
    w = W12, x = X12, m = 6;
  else
    w = W20, x = X20, m = 10;
  const double tp = 2 * PI;
  const double signs[2] = {-1.0, 1.0};
  double hk = h * k, bvn = 0;
  if (fabs(r) < 0.925) {
    const double hs = (h * h + k * k) / 2, asr = asin(r) / 2;
    for (size_t i = 0; i < m; ++i)
      for (int t = 0; t < 2; ++t) {
        const double s = signs[t];
        const double sn = sin(asr * (1 + s * x[i]));
        bvn += w[i] * exp((sn * hk - hs) / (1 - sn * sn));
      }
    return clampd(bvn * asr / tp + phi_cdf(-h) * phi_cdf(-k), 0.0, 1.0);
  }
  if (r < 0) k = -k, hk = -hk;
  if (fabs(r) < 1) {
    const double as = (1 - r) * (1 + r);
    double a = sqrt(as);
    const double bs = (h - k) * (h - k);
    const double c = (4 - hk) / 8, d = (12 - hk) / 16;
    bvn = a * exp(-(bs / as + hk) / 2) * (1 - c * (bs - as) * (1 - d * bs / 5) / 3 + c * d * as * as / 5);
    if (hk > -160) {
      const double b = sqrt(bs);
      bvn -= exp(-hk / 2) * sqrt(tp) * phi_cdf(-b / a) * b * (1 - c * bs * (1 - d * bs / 5) / 3);
    }
    a /= 2;
    for (size_t i = 0; i < m; ++i)
      for (int t = 0; t < 2; ++t) {
        const double s = signs[t];
        const double xs = pow(a * (1 + s * x[i]), 2), rs = sqrt(1 - xs);
        bvn += a * w[i] * exp(-(bs / xs + hk) / 2) * (exp(-hk * (1 - rs) / (2 * (1 + rs))) / rs - (1 + c * xs * (1 + d * xs)));
      }
    bvn = -bvn / tp;
  }
  if (r > 0) {
    bvn += phi_cdf(-(h < k ? k : h));
  } else {
    const double diff = phi_cdf(-h) - phi_cdf(-k);
    bvn = -bvn + (0.0 < diff ? diff : 0.0);
  }
  return clampd(bvn, 0.0, 1.0);
}

static double bvn_cdf(double h, double k, double rho) {
  if (rho == 1) return phi_cdf(k < h ? k : h);
  if (rho == -1) {
    const double diff = phi_cdf(h) - phi_cdf(-k);
    return 0.0 < diff ? diff : 0.0;
  }
  return bvnu(-h, -k, rho);
}

datamunge_status datamunge_stats_bivariate_normal_cdf(double h, double k, double rho, double* out) {
  if (isnan(h) || isnan(k) || !(rho >= -1 && rho <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "bivariate_normal_cdf: arguments must be numbers and |rho| <= 1");
  *out = bvn_cdf(h, k, rho);
  return DATAMUNGE_OK;
}

static double bvn_pdf(double h, double k, double rho) {
  if (isinf(h) || isinf(k)) return 0.0;
  const double s = 1 - rho * rho;
  return exp(-(h * h - 2 * rho * h * k + k * k) / (2 * s)) / (2 * PI * sqrt(s));
}

static double bvn_dh(double h, double k, double rho) {
  if (isinf(h) || k == -INFINITY) return 0.0;
  if (k == INFINITY) return phi_pdf(h);
  return phi_pdf(h) * phi_cdf((k - rho * h) / sqrt(1 - rho * rho));
}

/* Cleaned table (r x c, no empty margins) and workspaces. */
typedef struct {
  double* n;
  size_t r, c;
  double total;
  /* workspaces */
  double *ea, *eb, *f, *fr, *fh, *fk, *p, *dp;
} Model;

static void model_free(Model* m) {
  datamunge_free(m->n);
  datamunge_free(m->ea);
  datamunge_free(m->eb);
  datamunge_free(m->f);
  datamunge_free(m->fr);
  datamunge_free(m->fh);
  datamunge_free(m->fk);
  datamunge_free(m->p);
  datamunge_free(m->dp);
  memset(m, 0, sizeof *m);
}

static datamunge_status model_alloc(Model* m) {
  const size_t r = m->r, c = m->c, g = (r + 1) * (c + 1), q = r + c - 1;
  m->ea = (double*)alloc_n(r + 1, sizeof(double));
  m->eb = (double*)alloc_n(c + 1, sizeof(double));
  m->f = (double*)alloc_n(g, sizeof(double));
  m->fr = (double*)alloc_n(g, sizeof(double));
  m->fh = (double*)alloc_n(g, sizeof(double));
  m->fk = (double*)alloc_n(g, sizeof(double));
  m->p = (double*)alloc_n(r * c, sizeof(double));
  m->dp = (double*)alloc_n(r * c, q * sizeof(double));
  if (!m->ea || !m->eb || !m->f || !m->fr || !m->fh || !m->fk || !m->p || !m->dp) return no_memory();
  return DATAMUNGE_OK;
}

/* Cell probabilities p and derivatives dp w.r.t. (rho, row thresholds, column thresholds). */
static void cells(Model* m, const double* theta) {
  const size_t r = m->r, c = m->c, q = r + c - 1;
  const double rho = theta[0];
  m->ea[0] = -INFINITY;
  for (size_t i = 0; i + 1 < r; ++i) m->ea[1 + i] = theta[1 + i];
  m->ea[r] = INFINITY;
  m->eb[0] = -INFINITY;
  for (size_t j = 0; j + 1 < c; ++j) m->eb[1 + j] = theta[r + j];
  m->eb[c] = INFINITY;
  for (size_t i = 0; i <= r; ++i)
    for (size_t j = 0; j <= c; ++j) {
      const size_t g = i * (c + 1) + j;
      m->f[g] = bvn_cdf(m->ea[i], m->eb[j], rho);
      m->fr[g] = bvn_pdf(m->ea[i], m->eb[j], rho);
      m->fh[g] = bvn_dh(m->ea[i], m->eb[j], rho);
      m->fk[g] = bvn_dh(m->eb[j], m->ea[i], rho);
    }
  for (size_t k = 0; k < r * c * q; ++k) m->dp[k] = 0.0;
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j < c; ++j) {
      const size_t g00 = i * (c + 1) + j, g01 = g00 + 1, g10 = g00 + c + 1, g11 = g10 + 1;
      const size_t cell = i * c + j;
      const double raw = m->f[g11] - m->f[g01] - m->f[g10] + m->f[g00];
      m->p[cell] = raw < 1e-300 ? 1e-300 : raw;
      double* d = &m->dp[cell * q];
      d[0] = m->fr[g11] - m->fr[g01] - m->fr[g10] + m->fr[g00];
      if (i + 1 < r) d[1 + i] += m->fh[g11] - m->fh[g10];
      if (i > 0) d[i] -= m->fh[g01] - m->fh[g00];
      if (j + 1 < c) d[r + j] += m->fk[g11] - m->fk[g01];
      if (j > 0) d[r + j - 1] -= m->fk[g10] - m->fk[g00];
    }
}

/* Log-likelihood, score (q) and expected information (q x q) for the first q parameters. */
static double evaluate(Model* m, const double* theta, size_t q, double* score, double* info) {
  cells(m, theta);
  const size_t all = m->r + m->c - 1;
  double ll = 0;
  for (size_t u = 0; u < q; ++u) score[u] = 0.0;
  for (size_t u = 0; u < q * q; ++u) info[u] = 0.0;
  for (size_t cell = 0; cell < m->r * m->c; ++cell) {
    const double cnt = m->n[cell];
    if (cnt > 0) ll += cnt * log(m->p[cell]);
    const double* d = &m->dp[cell * all];
    for (size_t u = 0; u < q; ++u) {
      score[u] += cnt * d[u] / m->p[cell];
      for (size_t v = 0; v < q; ++v) info[u * q + v] += m->total * d[u] * d[v] / m->p[cell];
    }
  }
  return ll;
}

static int admissible(const Model* m, const double* theta) {
  if (!(fabs(theta[0]) <= MAX_RHO)) return 0;
  for (size_t i = 2; i < m->r; ++i)
    if (!(theta[i] > theta[i - 1])) return 0;
  for (size_t j = m->r + 1; j < m->r + m->c - 1; ++j)
    if (!(theta[j] > theta[j - 1])) return 0;
  return 1;
}

/* Cholesky solve of a q x q SPD system; *ok = 0 when not positive definite. */
static datamunge_status spd_solve(const double* a, size_t q, const double* v, double* x, double* l, int* ok) {
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, q, q), datamunge_mat_f64_of(l, q, q), ok));
  if (!*ok) return DATAMUNGE_OK;
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, q, q), 1,
                                                          datamunge_cvec_f64_of(v, q), datamunge_vec_f64_of(x, q));
}

/* Fisher scoring with step halving on the first q parameters. */
static datamunge_status fit(Model* m, double* theta, size_t q, const datamunge_stats_PolychoricOptions* o,
                            size_t* it, int* converged) {
  const size_t all = m->r + m->c - 1;
  datamunge_status st = DATAMUNGE_OK;
  double* score = (double*)alloc_n(q, sizeof(double));
  double* info = (double*)alloc_n(q, q * sizeof(double));
  double* s2 = (double*)alloc_n(q, sizeof(double));
  double* i2 = (double*)alloc_n(q, q * sizeof(double));
  double* step = (double*)alloc_n(q, sizeof(double));
  double* l = (double*)alloc_n(q, q * sizeof(double));
  double* trial = (double*)alloc_n(all, sizeof(double));
  *converged = 0;
  if (!score || !info || !s2 || !i2 || !step || !l || !trial) {
    st = no_memory();
    goto done;
  }
  double ll = evaluate(m, theta, q, score, info);
  for (*it = 0; *it < o->max_iterations; ++*it) {
    int ok = 0;
    st = spd_solve(info, q, score, step, l, &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) goto done;
    double size = 0;
    for (size_t u = 0; u < q; ++u) {
      const double a = fabs(step[u]);
      size = size < a ? a : size;
    }
    if (size < o->tolerance) {
      *converged = 1;
      goto done;
    }
    double t = 1;
    int moved = 0;
    for (int halve = 0; halve < 60; ++halve, t /= 2) {
      memcpy(trial, theta, all * sizeof(double));
      for (size_t u = 0; u < q; ++u) trial[u] += t * step[u];
      trial[0] = clampd(trial[0], -MAX_RHO, MAX_RHO);
      if (!admissible(m, trial)) continue;
      const double l2 = evaluate(m, trial, q, s2, i2);
      if (l2 >= ll - 1e-12 * fabs(ll)) {
        memcpy(theta, trial, all * sizeof(double));
        ll = l2;
        memcpy(score, s2, q * sizeof(double));
        memcpy(info, i2, q * q * sizeof(double));
        moved = 1;
        break;
      }
    }
    if (!moved) {
      *converged = fabs(theta[0]) >= MAX_RHO;
      goto done;
    }
  }
done:
  datamunge_free(score);
  datamunge_free(info);
  datamunge_free(s2);
  datamunge_free(i2);
  datamunge_free(step);
  datamunge_free(l);
  datamunge_free(trial);
  return st;
}

/* Negative Hessian (q x q) by central differences of the analytic score. */
static datamunge_status observed_information(Model* m, const double* theta, size_t q, double* h) {
  const size_t all = m->r + m->c - 1;
  double* sp = (double*)alloc_n(q, sizeof(double));
  double* sm = (double*)alloc_n(q, sizeof(double));
  double* dummy = (double*)alloc_n(q, q * sizeof(double));
  double* tp = (double*)alloc_n(all, sizeof(double));
  double* tm = (double*)alloc_n(all, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!sp || !sm || !dummy || !tp || !tm) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k < q * q; ++k) h[k] = 0.0;
  for (size_t v = 0; v < q; ++v) {
    const double av = fabs(theta[v]);
    const double e = 1e-6 * (1.0 < av ? av : 1.0);
    memcpy(tp, theta, all * sizeof(double));
    memcpy(tm, theta, all * sizeof(double));
    tp[v] += e, tm[v] -= e;
    evaluate(m, tp, q, sp, dummy);
    evaluate(m, tm, q, sm, dummy);
    for (size_t u = 0; u < q; ++u) h[u * q + v] = -(sp[u] - sm[u]) / (2 * e);
  }
  for (size_t u = 0; u < q; ++u)
    for (size_t v = 0; v < u; ++v) h[u * q + v] = h[v * q + u] = (h[u * q + v] + h[v * q + u]) / 2;
done:
  datamunge_free(sp);
  datamunge_free(sm);
  datamunge_free(dummy);
  datamunge_free(tp);
  datamunge_free(tm);
  return st;
}

datamunge_stats_PolychoricOptions datamunge_stats_PolychoricOptions_default(void) {
  datamunge_stats_PolychoricOptions o;
  o.estimator = DATAMUNGE_STATS_POLYCHORIC_TWO_STEP;
  o.confidence = 0.95;
  o.max_iterations = 200;
  o.tolerance = 1e-11;
  return o;
}

void datamunge_stats_PolychoricCorrelation_clear(datamunge_stats_PolychoricCorrelation* r) {
  if (!r) return;
  datamunge_free(r->row_thresholds);
  datamunge_free(r->column_thresholds);
  datamunge_free(r->row_threshold_se);
  datamunge_free(r->column_threshold_se);
  r->row_thresholds = r->column_thresholds = r->row_threshold_se = r->column_threshold_se = NULL;
}

#define VAT(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])

datamunge_status datamunge_stats_polychoric_correlation(const datamunge_cvec_f64* table, size_t nrows,
                                                        const datamunge_stats_PolychoricOptions* options,
                                                        datamunge_stats_PolychoricCorrelation* out) {
  memset(out, 0, sizeof *out);
  if (nrows == 0 || !(options->confidence > 0 && options->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polychoric_correlation: need a table and confidence in (0, 1)");
  const size_t cols = table[0].size;
  for (size_t i = 0; i < nrows; ++i) {
    if (table[i].size != cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polychoric_correlation: table rows must have equal length");
    for (size_t j = 0; j < cols; ++j) {
      const double v = VAT(table[i], j);
      if (!isfinite(v) || v < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "polychoric_correlation: counts must be finite and nonnegative");
    }
  }
  datamunge_status st = DATAMUNGE_OK;
  Model model;
  memset(&model, 0, sizeof model);
  size_t* keep_r = (size_t*)alloc_n(nrows, sizeof(size_t));
  size_t* keep_c = (size_t*)alloc_n(cols, sizeof(size_t));
  double *theta = NULL, *obs = NULL, *se = NULL, *e = NULL, *col = NULL, *l = NULL, *score = NULL, *info = NULL;
  if (!keep_r || !keep_c) {
    st = no_memory();
    goto done;
  }
  size_t nr = 0, nc = 0;
  for (size_t i = 0; i < nrows; ++i) {
    double s = 0;
    for (size_t j = 0; j < cols; ++j) s += VAT(table[i], j);
    if (s > 0) keep_r[nr++] = i;
  }
  for (size_t j = 0; j < cols; ++j) {
    double s = 0;
    for (size_t i = 0; i < nrows; ++i) s += VAT(table[i], j);
    if (s > 0) keep_c[nc++] = j;
  }
  if (nr < 2 || nc < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "polychoric_correlation: need at least two nonempty rows and columns");
    goto done;
  }
  model.r = nr, model.c = nc;
  model.n = (double*)alloc_n(nr, nc * sizeof(double));
  if (!model.n) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < nr; ++i)
    for (size_t j = 0; j < nc; ++j) {
      model.n[i * nc + j] = VAT(table[keep_r[i]], keep_c[j]);
      model.total += model.n[i * nc + j];
    }
  st = model_alloc(&model);
  if (st != DATAMUNGE_OK) goto done;
  const size_t r = nr, c = nc, q_all = r + c - 1;
  theta = (double*)alloc_n(q_all, sizeof(double));
  if (!theta) {
    st = no_memory();
    goto done;
  }
  double cum = 0;
  for (size_t i = 0; i + 1 < r; ++i) {
    for (size_t j = 0; j < c; ++j) cum += model.n[i * c + j];
    st = datamunge_random_normal_quantile(cum / model.total, 0.0, 1.0, &theta[1 + i]);
    if (st != DATAMUNGE_OK) goto done;
  }
  cum = 0;
  for (size_t j = 0; j + 1 < c; ++j) {
    for (size_t i = 0; i < r; ++i) cum += model.n[i * c + j];
    st = datamunge_random_normal_quantile(cum / model.total, 0.0, 1.0, &theta[r + j]);
    if (st != DATAMUNGE_OK) goto done;
  }
  size_t it = 0;
  int conv = 0;
  st = fit(&model, theta, 1, options, &it, &conv);
  if (st != DATAMUNGE_OK) goto done;
  out->converged = conv;
  out->iterations = it;
  const int ml = options->estimator == DATAMUNGE_STATS_POLYCHORIC_MAXIMUM_LIKELIHOOD;
  if (ml) {
    st = fit(&model, theta, q_all, options, &it, &conv);
    if (st != DATAMUNGE_OK) goto done;
    out->converged = conv;
    out->iterations += it;
  }
  const size_t q = ml ? q_all : 1;
  obs = (double*)alloc_n(q, q * sizeof(double));
  se = (double*)alloc_n(q, sizeof(double));
  e = (double*)alloc_n(q, sizeof(double));
  col = (double*)alloc_n(q, sizeof(double));
  l = (double*)alloc_n(q, q * sizeof(double));
  score = (double*)alloc_n(1, sizeof(double));
  info = (double*)alloc_n(1, sizeof(double));
  out->row_thresholds = (double*)alloc_n(r - 1, sizeof(double));
  out->column_thresholds = (double*)alloc_n(c - 1, sizeof(double));
  if (ml) {
    out->row_threshold_se = (double*)alloc_n(r - 1, sizeof(double));
    out->column_threshold_se = (double*)alloc_n(c - 1, sizeof(double));
  }
  if (!obs || !se || !e || !col || !l || !score || !info || !out->row_thresholds || !out->column_thresholds ||
      (ml && (!out->row_threshold_se || !out->column_threshold_se))) {
    st = no_memory();
    goto done;
  }
  st = observed_information(&model, theta, q, obs);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t u = 0; u < q; ++u) {
    se[u] = NAN;
    for (size_t k = 0; k < q; ++k) e[k] = 0.0;
    e[u] = 1;
    int ok = 0;
    st = spd_solve(obs, q, e, col, l, &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (ok) se[u] = sqrt(col[u]);
  }
  out->rho = theta[0];
  out->standard_error = se[0];
  double z = 0;
  st = datamunge_random_normal_quantile(1 - (1 - options->confidence) / 2, 0.0, 1.0, &z);
  if (st != DATAMUNGE_OK) goto done;
  const double fz = atanh(out->rho), dz = z * out->standard_error / (1 - out->rho * out->rho);
  out->lower = tanh(fz - dz), out->upper = tanh(fz + dz);
  out->rows = r, out->columns = c;
  memcpy(out->row_thresholds, theta + 1, (r - 1) * sizeof(double));
  memcpy(out->column_thresholds, theta + r, (c - 1) * sizeof(double));
  if (ml) {
    memcpy(out->row_threshold_se, se + 1, (r - 1) * sizeof(double));
    memcpy(out->column_threshold_se, se + r, (c - 1) * sizeof(double));
  }
  out->log_likelihood = evaluate(&model, theta, 1, score, info);
  double saturated = 0;
  for (size_t k = 0; k < r * c; ++k)
    if (model.n[k] > 0) saturated += model.n[k] * log(model.n[k] / model.total);
  {
    const double lr = 2 * (saturated - out->log_likelihood);
    out->chi_square = 0.0 < lr ? lr : 0.0;
  }
  out->df = (double)(r * c) - (double)r - (double)c;
  if (out->df > 0) {
    st = datamunge_random_chi_squared_survival(out->chi_square, out->df, &out->p_value);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    out->p_value = NAN;
  }
  out->n = model.total;
done:
  model_free(&model);
  datamunge_free(keep_r);
  datamunge_free(keep_c);
  datamunge_free(theta);
  datamunge_free(obs);
  datamunge_free(se);
  datamunge_free(e);
  datamunge_free(col);
  datamunge_free(l);
  datamunge_free(score);
  datamunge_free(info);
  if (st != DATAMUNGE_OK) datamunge_stats_PolychoricCorrelation_clear(out);
  return st;
}

/* Sorted distinct values of v (insertion into a sorted set). */
static size_t distinct(const int* v, size_t n, int* out) {
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = k;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (out[mid] < v[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo < k && out[lo] == v[i]) continue;
    memmove(out + lo + 1, out + lo, (k - lo) * sizeof(int));
    out[lo] = v[i];
    ++k;
  }
  return k;
}

static size_t index_of(const int* sorted, size_t k, int v) {
  size_t lo = 0, hi = k;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (sorted[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

datamunge_status datamunge_stats_polychoric_correlation_codes(const int* x, size_t nx, const int* y, size_t ny,
                                                              const datamunge_stats_PolychoricOptions* options,
                                                              datamunge_stats_PolychoricCorrelation* out) {
  memset(out, 0, sizeof *out);
  if (nx != ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polychoric_correlation: x and y need the same length");
  datamunge_status st = DATAMUNGE_OK;
  int* rx = (int*)alloc_n(nx, sizeof(int));
  int* ry = (int*)alloc_n(ny, sizeof(int));
  double* counts = NULL;
  datamunge_cvec_f64* rows = NULL;
  if (!rx || !ry) {
    st = no_memory();
    goto done;
  }
  const size_t kx = distinct(x, nx, rx), ky = distinct(y, ny, ry);
  if (kx < 2 || ky < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "polychoric_correlation: each variable needs at least two categories");
    goto done;
  }
  counts = (double*)alloc_n(kx, ky * sizeof(double));
  rows = (datamunge_cvec_f64*)alloc_n(kx, sizeof(datamunge_cvec_f64));
  if (!counts || !rows) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < nx; ++i) counts[index_of(rx, kx, x[i]) * ky + index_of(ry, ky, y[i])] += 1;
  for (size_t i = 0; i < kx; ++i) rows[i] = datamunge_cvec_f64_of(counts + i * ky, ky);
  st = datamunge_stats_polychoric_correlation(rows, kx, options, out);
done:
  datamunge_free(rx);
  datamunge_free(ry);
  datamunge_free(counts);
  datamunge_free(rows);
  return st;
}

datamunge_status datamunge_stats_tetrachoric_correlation(double a, double b, double c, double d,
                                                         const datamunge_stats_PolychoricOptions* options,
                                                         datamunge_stats_PolychoricCorrelation* out) {
  const double t[4] = {a, b, c, d};
  const datamunge_cvec_f64 rows[2] = {datamunge_cvec_f64_of(t, 2), datamunge_cvec_f64_of(t + 2, 2)};
  return datamunge_stats_polychoric_correlation(rows, 2, options, out);
}

datamunge_status datamunge_stats_polychoric_matrix(const int* const* columns, const size_t* sizes, size_t p,
                                                   datamunge_mat_f64 out) {
  if (p < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polychoric_matrix: need at least two variables");
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) out.data[(ptrdiff_t)i * out.row_stride + (ptrdiff_t)j * out.col_stride] = 1.0;
  const datamunge_stats_PolychoricOptions o = datamunge_stats_PolychoricOptions_default();
  for (size_t i = 0; i < p; ++i)
    for (size_t j = i + 1; j < p; ++j) {
      datamunge_stats_PolychoricCorrelation r;
      DATAMUNGE_TRY(datamunge_stats_polychoric_correlation_codes(columns[i], sizes[i], columns[j], sizes[j], &o, &r));
      out.data[(ptrdiff_t)i * out.row_stride + (ptrdiff_t)j * out.col_stride] =
          out.data[(ptrdiff_t)j * out.row_stride + (ptrdiff_t)i * out.col_stride] = r.rho;
      datamunge_stats_PolychoricCorrelation_clear(&r);
    }
  return DATAMUNGE_OK;
}
