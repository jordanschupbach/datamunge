/** @file partial_correlation.c
 *  @brief Residual-based partial and semipartial correlations, matrix forms, tests and intervals. */
#include <datamunge/stats/partial_correlation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define VAT(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "partial correlation: out of memory");
}

static void* alloc_n(size_t count, size_t size) {
  if (size != 0 && count > SIZE_MAX / size) return NULL;
  return datamunge_calloc(count == 0 ? 1 : count, size);
}

/* Stable merge sort of indices by v (ascending). */
static void sort_index(size_t* idx, size_t* tmp, size_t n, const double* v) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[idx[j]] < v[idx[i]] ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

/* Stable merge sort of doubles (ascending). */
static void sort_doubles(double* a, double* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof(double));
  }
}

/* Average ranks (1-based) of v[0..n) into r. */
static datamunge_status ranks(const double* v, size_t n, double* r) {
  size_t* idx = (size_t*)alloc_n(n, sizeof(size_t));
  size_t* tmp = (size_t*)alloc_n(n, sizeof(size_t));
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  sort_index(idx, tmp, n, v);
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) ++j;
    const double mean = ((double)i + (double)j) / 2 + 1;
    for (size_t k = i; k <= j; ++k) r[idx[k]] = mean;
    i = j + 1;
  }
  datamunge_free(idx);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/* Residuals of v (selected rows) on an intercept and the k columns z; res has m = rows count. */
static datamunge_status residualize(const double* v, double* const* z, size_t k, const size_t* rows, size_t m,
                                    double* res) {
  datamunge_status st = DATAMUNGE_OK;
  double* mz = (double*)alloc_n(k, sizeof(double));
  if (!mz) return no_memory();
  double mv = 0;
  for (size_t t = 0; t < m; ++t) {
    const size_t r = rows[t];
    mv += v[r] / (double)m;
    for (size_t j = 0; j < k; ++j) mz[j] += z[j][r] / (double)m;
  }
  for (size_t i = 0; i < m; ++i) res[i] = v[rows[i]] - mv;
  if (k == 0) {
    datamunge_free(mz);
    return DATAMUNGE_OK;
  }
  double* g = (double*)alloc_n(k, k * sizeof(double));
  double* l = (double*)alloc_n(k, k * sizeof(double));
  double* b = (double*)alloc_n(k, sizeof(double));
  double* beta = (double*)alloc_n(k, sizeof(double));
  if (!g || !l || !b || !beta) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < m; ++i)
    for (size_t a = 0; a < k; ++a) {
      const double za = z[a][rows[i]] - mz[a];
      b[a] += za * res[i];
      for (size_t c = 0; c <= a; ++c) g[a * k + c] += za * (z[c][rows[i]] - mz[c]);
    }
  for (size_t a = 0; a < k; ++a)
    for (size_t c = 0; c < a; ++c) g[c * k + a] = g[a * k + c];
  int ok = 0;
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(g, k, k), datamunge_mat_f64_of(l, k, k), &ok);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t a = 0; ok && a < k; ++a) ok = l[a * k + a] * l[a * k + a] > 1e-10 * g[a * k + a];
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "partial correlation: covariates are collinear");
    goto done;
  }
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, k, k), 1,
                                                        datamunge_cvec_f64_of(b, k), datamunge_vec_f64_of(beta, k));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < m; ++i)
    for (size_t a = 0; a < k; ++a) res[i] -= beta[a] * (z[a][rows[i]] - mz[a]);
done:
  datamunge_free(mz);
  datamunge_free(g);
  datamunge_free(l);
  datamunge_free(b);
  datamunge_free(beta);
  return st;
}

static double pearson(const double* a, const double* b, size_t size) {
  const double n = (double)size;
  double ma = 0, mb = 0;
  for (size_t i = 0; i < size; ++i) ma += a[i] / n, mb += b[i] / n;
  double sab = 0, saa = 0, sbb = 0;
  for (size_t i = 0; i < size; ++i) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) * (a[i] - ma);
    sbb += (b[i] - mb) * (b[i] - mb);
  }
  return sab / sqrt(saa * sbb);
}

/* libstdc++-compatible clamp: min(max(v, lo), hi). */
static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static datamunge_status finish(datamunge_stats_AdjustedCorrelation* r, double confidence) {
  const double n = (double)r->n, k = (double)r->covariates;
  r->df = n - 2 - k;
  const double e = clampd(r->estimate, -1.0, 1.0);
  r->statistic = fabs(e) < 1 ? e * sqrt(r->df / (1 - e * e)) : copysign(INFINITY, e);
  if (isfinite(r->statistic)) {
    double c = 0;
    DATAMUNGE_TRY(datamunge_random_student_t_cdf(-fabs(r->statistic), r->df, &c));
    r->p_value = 2 * c;
  } else {
    r->p_value = 0.0;
  }
  double q = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &q));
  const double z = q / sqrt(n - 3 - k);
  const double fz = atanh(clampd(e, -1 + 1e-15, 1 - 1e-15));
  r->lower = tanh(fz - z), r->upper = tanh(fz + z);
  return DATAMUNGE_OK;
}

/* Working data of one adjusted correlation. */
typedef struct {
  const double* xs;
  const double* ys;
  double* const* zs;
  size_t k;
  int semi;
  double* xr;
  double* yr;
} Work;

static datamunge_status estimate_rows(Work* w, const size_t* rows, size_t m, double* out) {
  if (w->semi) {
    for (size_t i = 0; i < m; ++i) w->xr[i] = w->xs[rows[i]];
  } else {
    DATAMUNGE_TRY(residualize(w->xs, w->zs, w->k, rows, m, w->xr));
  }
  DATAMUNGE_TRY(residualize(w->ys, w->zs, w->k, rows, m, w->yr));
  *out = pearson(w->xr, w->yr, m);
  return DATAMUNGE_OK;
}

static datamunge_status adjusted(datamunge_cvec_f64 x, datamunge_cvec_f64 y, const datamunge_cvec_f64* z, size_t k,
                                 const datamunge_stats_PartialOptions* o, int semi, const char* fn,
                                 datamunge_stats_AdjustedCorrelation* r) {
  const size_t n = x.size;
  int same = y.size == n;
  for (size_t j = 0; same && j < k; ++j) same = z[j].size == n;
  if (!same) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: all variables need the same length", fn);
  if (n <= k + 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need more than k + 3 observations", fn);
  if (!(o->confidence > 0 && o->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: confidence must be in (0, 1)", fn);
  int finite = 1;
  for (size_t i = 0; finite && i < n; ++i) finite = isfinite(VAT(x, i));
  for (size_t i = 0; finite && i < n; ++i) finite = isfinite(VAT(y, i));
  for (size_t j = 0; finite && j < k; ++j)
    for (size_t i = 0; finite && i < n; ++i) finite = isfinite(VAT(z[j], i));
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: values must be finite", fn);

  datamunge_status st = DATAMUNGE_OK;
  double* raw = (double*)alloc_n(k + 2, n * sizeof(double));   /* x, y, z columns as given */
  double* data = (double*)alloc_n(k + 2, n * sizeof(double));  /* working (possibly ranked) */
  double** zs = (double**)alloc_n(k, sizeof(double*));
  size_t* rows = (size_t*)alloc_n(n, sizeof(size_t));
  double* xr = (double*)alloc_n(n, sizeof(double));
  double* yr = (double*)alloc_n(n, sizeof(double));
  double* boot = (double*)alloc_n(o->bootstrap, sizeof(double));
  double* tmp = (double*)alloc_n(o->bootstrap, sizeof(double));
  if (!raw || !data || !zs || !rows || !xr || !yr || !boot || !tmp) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) raw[i] = VAT(x, i), raw[n + i] = VAT(y, i);
  for (size_t j = 0; j < k; ++j)
    for (size_t i = 0; i < n; ++i) raw[(j + 2) * n + i] = VAT(z[j], i);
  for (size_t c = 0; c < k + 2; ++c) {
    if (o->method == DATAMUNGE_STATS_PARTIAL_SPEARMAN) {
      st = ranks(raw + c * n, n, data + c * n);
      if (st != DATAMUNGE_OK) goto done;
    } else {
      memcpy(data + c * n, raw + c * n, n * sizeof(double));
    }
  }
  for (size_t j = 0; j < k; ++j) zs[j] = data + (j + 2) * n;
  Work w = {data, data + n, zs, k, semi, xr, yr};
  for (size_t i = 0; i < n; ++i) rows[i] = i;
  r->n = n, r->covariates = k;
  r->bootstrap_lower = NAN, r->bootstrap_upper = NAN;
  st = residualize(w.ys, zs, k, rows, n, yr);
  if (st != DATAMUNGE_OK) goto done;
  st = residualize(w.xs, zs, k, rows, n, xr);
  if (st != DATAMUNGE_OK) goto done;
  r->estimate = pearson(xr, yr, n);
  if (!isfinite(r->estimate)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: a variable has no residual variation", fn);
    goto done;
  }
  st = finish(r, o->confidence);
  if (st != DATAMUNGE_OK) goto done;
  if (semi) {
    st = estimate_rows(&w, rows, n, &r->estimate);
    if (st != DATAMUNGE_OK) goto done;
    r->lower = r->upper = NAN;
  }
  if (o->bootstrap > 0) {
    datamunge_random_SplitMix64 rng;
    datamunge_random_SplitMix64_seed(&rng, o->seed);
    size_t count = 0;
    for (size_t b = 0; b < o->bootstrap; ++b) {
      for (size_t i = 0; i < n; ++i) rows[i] = (size_t)(datamunge_random_SplitMix64_next(&rng) % n);
      double e = 0;
      st = estimate_rows(&w, rows, n, &e);
      if (st == DATAMUNGE_INVALID_ARGUMENT) { /* collinear resample */
        st = DATAMUNGE_OK;
        continue;
      }
      if (st != DATAMUNGE_OK) goto done;
      if (isfinite(e)) boot[count++] = e;
    }
    if (count > 0) {
      sort_doubles(boot, tmp, count);
      const double a = (1 - o->confidence) / 2;
      const double ps[2] = {a, 1 - a};
      double qv[2];
      for (int t = 0; t < 2; ++t) {
        const double h = ((double)count - 1) * ps[t];
        const size_t lo = (size_t)floor(h);
        const size_t hi = count - 1 < lo + 1 ? count - 1 : lo + 1;
        qv[t] = boot[lo] + (h - (double)lo) * (boot[hi] - boot[lo]);
      }
      r->bootstrap_lower = qv[0], r->bootstrap_upper = qv[1];
    }
  }
done:
  datamunge_free(raw);
  datamunge_free(data);
  datamunge_free(zs);
  datamunge_free(rows);
  datamunge_free(xr);
  datamunge_free(yr);
  datamunge_free(boot);
  datamunge_free(tmp);
  return st;
}

datamunge_stats_PartialOptions datamunge_stats_PartialOptions_default(void) {
  datamunge_stats_PartialOptions o;
  o.method = DATAMUNGE_STATS_PARTIAL_PEARSON;
  o.confidence = 0.95;
  o.bootstrap = 0;
  o.seed = 1;
  return o;
}

static void reset(datamunge_stats_AdjustedCorrelation* r) {
  memset(r, 0, sizeof *r);
  r->bootstrap_lower = NAN;
  r->bootstrap_upper = NAN;
}

datamunge_status datamunge_stats_partial_correlation(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
                                                     const datamunge_cvec_f64* covariates, size_t k,
                                                     const datamunge_stats_PartialOptions* options,
                                                     datamunge_stats_AdjustedCorrelation* out) {
  reset(out);
  return adjusted(x, y, covariates, k, options, 0, "partial_correlation", out);
}

datamunge_status datamunge_stats_semipartial_correlation(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
                                                         const datamunge_cvec_f64* covariates, size_t k,
                                                         const datamunge_stats_PartialOptions* options,
                                                         datamunge_stats_AdjustedCorrelation* out) {
  reset(out);
  return adjusted(x, y, covariates, k, options, 1, "semipartial_correlation", out);
}

datamunge_status datamunge_stats_partial_correlation_matrix(datamunge_cmat_f64 covariance, size_t n,
                                                            datamunge_mat_f64 partial,
                                                            datamunge_mat_f64 partial_p_value,
                                                            datamunge_mat_f64 semipartial,
                                                            datamunge_mat_f64 semipartial_p_value) {
  const size_t p = covariance.rows;
  if (covariance.cols != p || p < 2 || n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "partial_correlation_matrix: need a p x p matrix (p >= 2) and n > p");
  datamunge_status st = DATAMUNGE_OK;
  double* l = (double*)alloc_n(p, p * sizeof(double));
  double* inv = (double*)alloc_n(p, p * sizeof(double));
  double* e = (double*)alloc_n(p, sizeof(double));
  double* col = (double*)alloc_n(p, sizeof(double));
  int ok = 0;
  if (!l || !inv || !e || !col) {
    st = no_memory();
    goto done;
  }
  st = datamunge_linalg_cholesky_f64(covariance, datamunge_mat_f64_of(l, p, p), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "partial_correlation_matrix: matrix must be positive definite");
    goto done;
  }
  for (size_t i = 0; i < p; ++i) {
    for (size_t t = 0; t < p; ++t) e[t] = 0.0;
    e[i] = 1;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, p, p), ok,
                                                          datamunge_cvec_f64_of(e, p), datamunge_vec_f64_of(col, p));
    if (st != DATAMUNGE_OK) goto done;
    for (size_t t = 0; t < p; ++t) inv[t * p + i] = col[t];
  }
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) {
      AT(partial, i, j) = 1.0;
      AT(semipartial, i, j) = 1.0;
      AT(partial_p_value, i, j) = 0.0;
      AT(semipartial_p_value, i, j) = 0.0;
    }
  const double df = (double)n - (double)p;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) {
      if (i == j) continue;
      const double pc = -inv[i * p + j] / sqrt(inv[i * p + i] * inv[j * p + j]);
      const double sp = -inv[i * p + j] / sqrt(inv[i * p + i] * inv[j * p + j]) / sqrt(AT(covariance, i, i)) /
                        sqrt(fabs(inv[i * p + i] - inv[i * p + j] * inv[i * p + j] / inv[j * p + j]));
      AT(partial, i, j) = pc, AT(semipartial, i, j) = sp;
      const double t = pc * sqrt(df / (1 - pc * pc));
      double c = 0;
      st = datamunge_random_student_t_cdf(-fabs(t), df, &c);
      if (st != DATAMUNGE_OK) goto done;
      AT(partial_p_value, i, j) = AT(semipartial_p_value, i, j) = 2 * c;
    }
done:
  datamunge_free(l);
  datamunge_free(inv);
  datamunge_free(e);
  datamunge_free(col);
  return st;
}
