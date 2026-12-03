/** @file network_meta_analysis.c
 *  @brief Generalised least squares for contrast-based network meta-analysis. */
#include <datamunge/stats/network_meta_analysis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "network_meta_analysis: out of memory");
}

/* calloc of a x b elements of size s with overflow checking. */
static void* alloc3(size_t a, size_t b, size_t s) {
  if (b != 0 && a > SIZE_MAX / b) return NULL;
  return datamunge_calloc(a * b == 0 ? 1 : a * b, s);
}

/* Inverse of an SPD n x n row-major matrix by Cholesky and unit solves. */
static datamunge_status spd_inverse(const double* a, size_t n, double* out) {
  double* l = (double*)alloc3(n, n, sizeof(double));
  double* e = (double*)alloc3(n, 1, sizeof(double));
  double* col = (double*)alloc3(n, 1, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  int ok = 0;
  if (!l || !e || !col) {
    st = no_memory();
    goto done;
  }
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, n, n), datamunge_mat_f64_of(l, n, n), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "network_meta_analysis: a covariance or information matrix is not positive definite");
    goto done;
  }
  for (size_t c = 0; c < n; ++c) {
    for (size_t r = 0; r < n; ++r) e[r] = 0.0;
    e[c] = 1;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, n, n), ok,
                                                          datamunge_cvec_f64_of(e, n), datamunge_vec_f64_of(col, n));
    if (st != DATAMUNGE_OK) goto done;
    for (size_t r = 0; r < n; ++r) out[r * n + c] = col[r];
  }
done:
  datamunge_free(l);
  datamunge_free(e);
  datamunge_free(col);
  return st;
}

/* Stacked contrast rows of a set of studies. */
typedef struct {
  double* y;
  size_t* start;
  size_t* size;
  int* x; /* n x t design rows */
  size_t n, t;
} Stacked;

static void stacked_free(Stacked* s) {
  datamunge_free(s->y);
  datamunge_free(s->start);
  datamunge_free(s->size);
  datamunge_free(s->x);
  memset(s, 0, sizeof *s);
}

static datamunge_status stack(const datamunge_stats_NetworkStudy* studies, const size_t* members, size_t count,
                              size_t t, Stacked* s) {
  memset(s, 0, sizeof *s);
  size_t n = 0;
  for (size_t k = 0; k < count; ++k) n += studies[members[k]].effects_size;
  s->n = n;
  s->t = t;
  s->y = (double*)alloc3(n, 1, sizeof(double));
  s->start = (size_t*)alloc3(count, 1, sizeof(size_t));
  s->size = (size_t*)alloc3(count, 1, sizeof(size_t));
  s->x = (int*)alloc3(n, t, sizeof(int));
  if (!s->y || !s->start || !s->size || !s->x) {
    stacked_free(s);
    return no_memory();
  }
  size_t row = 0;
  for (size_t k = 0; k < count; ++k) {
    const datamunge_stats_NetworkStudy* st = &studies[members[k]];
    s->start[k] = row;
    s->size[k] = st->effects_size;
    for (size_t j = 0; j < st->effects_size; ++j, ++row) {
      s->y[row] = st->effects[j];
      s->x[row * t + st->treatments[j + 1]] = 1;
      s->x[row * t + st->treatments[0]] = -1;
    }
  }
  return DATAMUNGE_OK;
}

typedef struct {
  double* d;
  double* covariance; /* p x p */
  double q, trace_p_sigma, score, trace_ps_ps;
} GlsFit;

static void fit_free(GlsFit* f) {
  datamunge_free(f->d);
  datamunge_free(f->covariance);
  memset(f, 0, sizeof *f);
}

/* Block inverses of S_s + tau2 Sigma_s placed into the dense n x n weight matrix wm. */
static datamunge_status study_weights(const datamunge_stats_NetworkStudy* studies, const size_t* members,
                                      size_t count, const Stacked* s, double tau2, double* wm) {
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const datamunge_stats_NetworkStudy* sd = &studies[members[k]];
    const size_t m = sd->covariance.rows;
    double* v = (double*)alloc3(m, m, sizeof(double));
    double* w = (double*)alloc3(m, m, sizeof(double));
    if (!v || !w) {
      st = no_memory();
    } else {
      for (size_t a = 0; a < m; ++a)
        for (size_t b = 0; b < m; ++b) v[a * m + b] = AT(sd->covariance, a, b) + tau2 * (a == b ? 1.0 : 0.5);
      st = spd_inverse(v, m, w);
      if (st == DATAMUNGE_OK)
        for (size_t a = 0; a < s->size[k]; ++a)
          for (size_t b = 0; b < s->size[k]; ++b) wm[(s->start[k] + a) * s->n + s->start[k] + b] = w[a * m + b];
    }
    datamunge_free(v);
    datamunge_free(w);
  }
  return st;
}

static datamunge_status gls(const datamunge_stats_NetworkStudy* studies, const size_t* members, size_t count,
                            const Stacked* s, const size_t* params, size_t p, double tau2, int reml_terms,
                            GlsFit* f) {
  const size_t n = s->n;
  memset(f, 0, sizeof *f);
  double *wm = NULL, *x = NULL, *sigma = NULL, *wx = NULL, *info = NULL, *rhs = NULL, *l = NULL, *r = NULL,
         *wr = NULL, *pm = NULL, *ps = NULL, *sw = NULL;
  datamunge_status st = DATAMUNGE_OK;
  int ok = 0;
  wm = (double*)alloc3(n, n, sizeof(double));
  if (!wm) {
    st = no_memory();
    goto done;
  }
  st = study_weights(studies, members, count, s, tau2, wm);
  if (st != DATAMUNGE_OK) goto done;
  x = (double*)alloc3(n, p, sizeof(double));
  sigma = (double*)alloc3(n, n, sizeof(double));
  wx = (double*)alloc3(n, p, sizeof(double));
  info = (double*)alloc3(p, p, sizeof(double));
  rhs = (double*)alloc3(p, 1, sizeof(double));
  l = (double*)alloc3(p, p, sizeof(double));
  f->d = (double*)alloc3(p, 1, sizeof(double));
  f->covariance = (double*)alloc3(p, p, sizeof(double));
  r = (double*)alloc3(n, 1, sizeof(double));
  wr = (double*)alloc3(n, 1, sizeof(double));
  if (!x || !sigma || !wx || !info || !rhs || !l || !f->d || !f->covariance || !r || !wr) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k < count; ++k)
    for (size_t a = 0; a < s->size[k]; ++a)
      for (size_t b = 0; b < s->size[k]; ++b) sigma[(s->start[k] + a) * n + s->start[k] + b] = a == b ? 1.0 : 0.5;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) x[i * p + j] = s->x[i * s->t + params[j]];
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k < n; ++k) wx[i * p + j] += wm[i * n + k] * x[k * p + j];
  for (size_t a = 0; a < p; ++a) {
    for (size_t i = 0; i < n; ++i) rhs[a] += wx[i * p + a] * s->y[i];
    for (size_t b = 0; b < p; ++b)
      for (size_t i = 0; i < n; ++i) info[a * p + b] += x[i * p + a] * wx[i * p + b];
  }
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, p, p), datamunge_mat_f64_of(l, p, p), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_meta_analysis: the network is disconnected");
    goto done;
  }
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, p, p), ok,
                                                        datamunge_cvec_f64_of(rhs, p), datamunge_vec_f64_of(f->d, p));
  if (st != DATAMUNGE_OK) goto done;
  st = spd_inverse(info, p, f->covariance);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    r[i] = s->y[i];
    for (size_t j = 0; j < p; ++j) r[i] -= x[i * p + j] * f->d[j];
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < n; ++k) wr[i] += wm[i * n + k] * r[k];
  for (size_t i = 0; i < n; ++i) f->q += r[i] * wr[i];
  if (!reml_terms) goto done;
  pm = (double*)alloc3(n, n, sizeof(double));
  ps = (double*)alloc3(n, n, sizeof(double));
  sw = (double*)alloc3(n, 1, sizeof(double));
  if (!pm || !ps || !sw) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      double v = 0;
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < p; ++b) v += wx[i * p + a] * f->covariance[a * p + b] * wx[j * p + b];
      pm[i * n + j] = wm[i * n + j] - v;
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      for (size_t k = 0; k < n; ++k) ps[i * n + j] += pm[i * n + k] * sigma[k * n + j];
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < n; ++k) sw[i] += sigma[i * n + k] * wr[k];
  for (size_t i = 0; i < n; ++i) {
    f->trace_p_sigma += ps[i * n + i];
    f->score += wr[i] * sw[i];
    for (size_t j = 0; j < n; ++j) f->trace_ps_ps += ps[i * n + j] * ps[j * n + i];
  }
done:
  datamunge_free(wm);
  datamunge_free(x);
  datamunge_free(sigma);
  datamunge_free(wx);
  datamunge_free(info);
  datamunge_free(rhs);
  datamunge_free(l);
  datamunge_free(r);
  datamunge_free(wr);
  datamunge_free(pm);
  datamunge_free(ps);
  datamunge_free(sw);
  if (st != DATAMUNGE_OK) fit_free(f);
  return st;
}

void datamunge_stats_NetworkEstimates_clear(datamunge_stats_NetworkEstimates* e) {
  if (!e) return;
  datamunge_free(e->estimate);
  datamunge_free(e->standard_error);
  datamunge_free(e->lower);
  datamunge_free(e->upper);
  datamunge_free(e->p_value);
  datamunge_free(e->p_scores);
  memset(e, 0, sizeof *e);
}

void datamunge_stats_NetworkMetaAnalysis_clear(datamunge_stats_NetworkMetaAnalysis* r) {
  if (!r) return;
  datamunge_stats_NetworkEstimates_clear(&r->common);
  datamunge_stats_NetworkEstimates_clear(&r->random);
}

datamunge_stats_NetworkMetaOptions datamunge_stats_NetworkMetaOptions_default(void) {
  datamunge_stats_NetworkMetaOptions o;
  o.reference = 0;
  o.estimator = DATAMUNGE_STATS_NETWORK_TAU_DERSIMONIAN_LAIRD;
  o.confidence = 0.95;
  o.larger_is_better = 1;
  o.max_iterations = 1000;
  o.tolerance = 1e-12;
  return o;
}

static datamunge_status pairwise(const GlsFit* f, const size_t* params, size_t p, size_t t,
                                 const datamunge_stats_NetworkMetaOptions* options,
                                 datamunge_stats_NetworkEstimates* e) {
  datamunge_status st = DATAMUNGE_OK;
  double* d = (double*)alloc3(t, 1, sizeof(double));
  long* idx = (long*)alloc3(t, 1, sizeof(long));
  memset(e, 0, sizeof *e);
  e->treatments = t;
  e->estimate = (double*)alloc3(t, t, sizeof(double));
  e->standard_error = (double*)alloc3(t, t, sizeof(double));
  e->lower = (double*)alloc3(t, t, sizeof(double));
  e->upper = (double*)alloc3(t, t, sizeof(double));
  e->p_value = (double*)alloc3(t, t, sizeof(double));
  e->p_scores = (double*)alloc3(t, 1, sizeof(double));
  if (!d || !idx || !e->estimate || !e->standard_error || !e->lower || !e->upper || !e->p_value || !e->p_scores) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < t; ++i) idx[i] = -1;
  for (size_t j = 0; j < p; ++j) d[params[j]] = f->d[j], idx[params[j]] = (long)j;
#define COV(a, b) (idx[a] < 0 || idx[b] < 0 ? 0.0 : f->covariance[(size_t)idx[a] * p + (size_t)idx[b]])
  for (size_t k = 0; k < t * t; ++k) e->p_value[k] = 1.0;
  double z = 0;
  st = datamunge_random_normal_quantile(0.5 + options->confidence / 2, 0.0, 1.0, &z);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < t; ++i)
    for (size_t j = 0; j < t; ++j) {
      const double est = d[i] - d[j];
      const double raw = COV(i, i) + COV(j, j) - 2 * COV(i, j);
      const double var = 0.0 < raw ? raw : 0.0;
      const double se = sqrt(var);
      e->estimate[i * t + j] = est;
      e->standard_error[i * t + j] = se;
      e->lower[i * t + j] = est - z * se;
      e->upper[i * t + j] = est + z * se;
      if (i != j) {
        double c = 0;
        st = datamunge_random_normal_cdf(fabs(est / se), 0.0, 1.0, &c);
        if (st != DATAMUNGE_OK) goto done;
        e->p_value[i * t + j] = 2 * (1 - c);
      }
    }
#undef COV
  for (size_t i = 0; i < t; ++i) {
    for (size_t j = 0; j < t; ++j)
      if (j != i) {
        const double zz = e->estimate[i * t + j] / e->standard_error[i * t + j];
        double c = 0;
        st = datamunge_random_normal_cdf(options->larger_is_better ? zz : -zz, 0.0, 1.0, &c);
        if (st != DATAMUNGE_OK) goto done;
        e->p_scores[i] += c;
      }
    e->p_scores[i] /= (double)(t - 1);
  }
done:
  datamunge_free(d);
  datamunge_free(idx);
  if (st != DATAMUNGE_OK) datamunge_stats_NetworkEstimates_clear(e);
  return st;
}

datamunge_status datamunge_stats_network_study_from_arms(const size_t* treatments, size_t m, const double* estimates,
                                                         size_t estimates_size, const double* variances,
                                                         size_t variances_size, double* effects, double* covariance) {
  if (m < 2 || estimates_size != m || variances_size != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "network_study_from_arms: need at least two arms with matching estimates and variances");
  for (size_t a = 0; a < m; ++a) {
    if (!isfinite(estimates[a]) || !(variances[a] > 0) || !isfinite(variances[a]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "network_study_from_arms: estimates must be finite and variances positive");
    for (size_t b = 0; b < a; ++b)
      if (treatments[a] == treatments[b])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_study_from_arms: treatments must be distinct");
  }
  const size_t k = m - 1;
  for (size_t i = 0; i < k * k; ++i) covariance[i] = variances[0];
  for (size_t j = 1; j < m; ++j) {
    effects[j - 1] = estimates[j] - estimates[0];
    covariance[(j - 1) * k + j - 1] += variances[j];
  }
  return DATAMUNGE_OK;
}

/* Lexicographic comparison of sorted treatment keys. */
static int key_less(const size_t* a, size_t na, const size_t* b, size_t nb) {
  for (size_t i = 0; i < na && i < nb; ++i) {
    if (a[i] < b[i]) return 1;
    if (b[i] < a[i]) return 0;
  }
  return na < nb;
}

static void sort_sizes(size_t* v, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const size_t x = v[i];
    size_t j = i;
    for (; j > 0 && x < v[j - 1]; --j) v[j] = v[j - 1];
    v[j] = x;
  }
}

datamunge_status datamunge_stats_network_meta_analysis(const datamunge_stats_NetworkStudy* studies, size_t count,
                                                       const datamunge_stats_NetworkMetaOptions* options,
                                                       datamunge_stats_NetworkMetaAnalysis* out) {
  if (count == 0 || !(options->confidence > 0 && options->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_meta_analysis: need studies and confidence in (0, 1)");
  size_t t = 0;
  for (size_t k = 0; k < count; ++k) {
    const datamunge_stats_NetworkStudy* s = &studies[k];
    const size_t m = s->treatments_size;
    if (m < 2 || s->effects_size != m - 1 || s->covariance.rows != m - 1 || s->covariance.cols != m - 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "network_meta_analysis: each study needs arms - 1 effects and a matching covariance");
    for (size_t a = 0; a < m; ++a) {
      for (size_t b = 0; b < a; ++b)
        if (s->treatments[a] == s->treatments[b])
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "network_meta_analysis: treatments within a study must be distinct");
      const size_t next = s->treatments[a] + 1;
      t = t < next ? next : t;
    }
    for (size_t j = 0; j < s->effects_size; ++j)
      if (!isfinite(s->effects[j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_meta_analysis: effects must be finite");
  }
  if (t < 2 || options->reference >= t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "network_meta_analysis: need two or more treatments and a valid reference");

  datamunge_status st = DATAMUNGE_OK;
  size_t *all = NULL, *params = NULL, *order = NULL, *members = NULL, *keys = NULL, *key_start = NULL;
  Stacked stk, ds;
  GlsFit ce, f;
  memset(&stk, 0, sizeof stk);
  memset(&ds, 0, sizeof ds);
  memset(&ce, 0, sizeof ce);
  memset(&f, 0, sizeof f);
  memset(out, 0, sizeof *out);
  out->converged = 1;

  all = (size_t*)alloc3(count, 1, sizeof(size_t));
  params = (size_t*)alloc3(t, 1, sizeof(size_t));
  if (!all || !params) {
    st = no_memory();
    goto fail;
  }
  for (size_t k = 0; k < count; ++k) all[k] = k;
  st = stack(studies, all, count, t, &stk);
  if (st != DATAMUNGE_OK) goto fail;
  size_t p = 0;
  for (size_t j = 0; j < t; ++j)
    if (j != options->reference) params[p++] = j;
  out->treatments = t;
  out->studies = count;
  out->contrasts = stk.n;
  st = gls(studies, all, count, &stk, params, p, 0.0, 1, &ce);
  if (st != DATAMUNGE_OK) goto fail;
  st = pairwise(&ce, params, p, t, options, &out->common);
  if (st != DATAMUNGE_OK) goto fail;
  out->q = ce.q;
  out->q_df = (double)out->contrasts - (double)(t - 1);
  if (out->q_df > 0) {
    st = datamunge_random_chi_squared_survival(out->q, out->q_df, &out->q_p_value);
    if (st != DATAMUNGE_OK) goto fail;
  } else {
    out->q_p_value = NAN;
  }
  if (out->q_df > 0 && out->q > 0) {
    const double r = (out->q - out->q_df) / out->q;
    out->i2 = 100 * (0.0 < r ? r : 0.0);
  } else {
    out->i2 = 0.0;
  }

  /* Design-by-treatment decomposition: designs in lexicographic key order, studies in input order. */
  {
    size_t total = 0;
    for (size_t k = 0; k < count; ++k) total += studies[k].treatments_size;
    keys = (size_t*)alloc3(total, 1, sizeof(size_t));
    key_start = (size_t*)alloc3(count, 1, sizeof(size_t));
    order = (size_t*)alloc3(count, 1, sizeof(size_t));
    members = (size_t*)alloc3(count, 1, sizeof(size_t));
    if (!keys || !key_start || !order || !members) {
      st = no_memory();
      goto fail;
    }
    size_t pos = 0;
    for (size_t k = 0; k < count; ++k) {
      key_start[k] = pos;
      memcpy(keys + pos, studies[k].treatments, studies[k].treatments_size * sizeof(size_t));
      sort_sizes(keys + pos, studies[k].treatments_size);
      pos += studies[k].treatments_size;
      /* stable insertion of study k by key */
      size_t j = k;
      for (; j > 0 && key_less(keys + key_start[k], studies[k].treatments_size, keys + key_start[order[j - 1]],
                               studies[order[j - 1]].treatments_size);
           --j)
        order[j] = order[j - 1];
      order[j] = k;
    }
    size_t g = 0;
    while (g < count) {
      const size_t lead = order[g];
      const size_t* key = keys + key_start[lead];
      const size_t klen = studies[lead].treatments_size;
      size_t mcount = 0;
      while (g < count && !key_less(key, klen, keys + key_start[order[g]], studies[order[g]].treatments_size) &&
             !key_less(keys + key_start[order[g]], studies[order[g]].treatments_size, key, klen))
        members[mcount++] = order[g++];
      ++out->designs;
      st = stack(studies, members, mcount, t, &ds);
      if (st != DATAMUNGE_OK) goto fail;
      const double dfd = (double)ds.n - (double)(klen - 1);
      if (dfd > 0) {
        st = gls(studies, members, mcount, &ds, key + 1, klen - 1, 0.0, 0, &f);
        if (st != DATAMUNGE_OK) goto fail;
        out->q_within += f.q;
        out->q_within_df += dfd;
        fit_free(&f);
      }
      stacked_free(&ds);
    }
  }
  if (out->q_within_df > 0) {
    st = datamunge_random_chi_squared_survival(out->q_within, out->q_within_df, &out->q_within_p_value);
    if (st != DATAMUNGE_OK) goto fail;
  } else {
    out->q_within_p_value = NAN;
  }
  {
    const double r = out->q - out->q_within;
    out->q_between = 0.0 < r ? r : 0.0;
  }
  out->q_between_df = out->q_df - out->q_within_df;
  if (out->q_between_df > 0) {
    st = datamunge_random_chi_squared_survival(out->q_between, out->q_between_df, &out->q_between_p_value);
    if (st != DATAMUNGE_OK) goto fail;
  } else {
    out->q_between_p_value = NAN;
  }
  double tau2 = 0.0;
  if (out->q_df > 0) {
    const double r = (out->q - out->q_df) / ce.trace_p_sigma;
    tau2 = 0.0 < r ? r : 0.0;
  }
  if (options->estimator == DATAMUNGE_STATS_NETWORK_TAU_REML && out->q_df > 0) {
    out->converged = 0;
    for (out->iterations = 1; out->iterations <= options->max_iterations; ++out->iterations) {
      st = gls(studies, all, count, &stk, params, p, tau2, 1, &f);
      if (st != DATAMUNGE_OK) goto fail;
      const double raw = tau2 + (f.score - f.trace_p_sigma) / f.trace_ps_ps;
      fit_free(&f);
      const double next = 0.0 < raw ? raw : 0.0;
      const double change = fabs(next - tau2);
      tau2 = next;
      if (change <= options->tolerance * (1.0 < tau2 ? tau2 : 1.0)) {
        out->converged = 1;
        break;
      }
    }
    if (options->max_iterations < out->iterations) out->iterations = options->max_iterations;
  }
  out->tau2 = tau2;
  out->tau = sqrt(tau2);
  st = gls(studies, all, count, &stk, params, p, tau2, 0, &f);
  if (st != DATAMUNGE_OK) goto fail;
  st = pairwise(&f, params, p, t, options, &out->random);
  if (st != DATAMUNGE_OK) goto fail;
  goto done;
fail:
  datamunge_stats_NetworkMetaAnalysis_clear(out);
done:
  fit_free(&f);
  fit_free(&ce);
  stacked_free(&stk);
  stacked_free(&ds);
  datamunge_free(all);
  datamunge_free(params);
  datamunge_free(order);
  datamunge_free(members);
  datamunge_free(keys);
  datamunge_free(key_start);
  return st;
}

datamunge_status datamunge_stats_network_rankings(datamunge_cmat_f64 estimate, datamunge_cmat_f64 standard_error,
                                                  int larger_is_better, size_t draws, uint64_t seed,
                                                  datamunge_mat_f64 probability, datamunge_mat_f64 cumulative,
                                                  double* sucra, double* mean_rank) {
  const size_t t = estimate.rows;
  if (t < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_rankings: need at least 2 treatments");
  if (draws == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_rankings: need at least one draw");
  if (standard_error.rows != t || standard_error.cols != t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_rankings: standard-error matrix has the wrong shape");
  if (estimate.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_rankings: estimate matrix has no columns");
  const size_t m = t - 1;
  datamunge_status st = DATAMUNGE_OK;
  double* mean = (double*)alloc3(m, 1, sizeof(double));
  double* cov = (double*)alloc3(m, m, sizeof(double));
  double* chol = (double*)alloc3(m, m, sizeof(double));
  double* counts = (double*)alloc3(t, t, sizeof(double));
  double* z = (double*)alloc3(m, 1, sizeof(double));
  double* d = (double*)alloc3(t, 1, sizeof(double));
  size_t* order = (size_t*)alloc3(t, 1, sizeof(size_t));
  if (!mean || !cov || !chol || !counts || !z || !d || !order) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "network_rankings: out of memory");
    goto done;
  }
#define VAR(i, j) (AT(standard_error, i, j) * AT(standard_error, i, j))
  for (size_t i = 0; i < m; ++i) {
    mean[i] = AT(estimate, i + 1, 0);
    for (size_t j = 0; j < m; ++j)
      cov[i * m + j] = i == j ? VAR(i + 1, 0) : (VAR(i + 1, 0) + VAR(j + 1, 0) - VAR(i + 1, j + 1)) / 2;
  }
#undef VAR
  double scale = 0;
  for (size_t i = 0; i < m; ++i) scale = scale < cov[i * m + i] ? cov[i * m + i] : scale;
  for (size_t j = 0; j < m; ++j) {
    double dd = cov[j * m + j];
    for (size_t k = 0; k < j; ++k) dd -= chol[j * m + k] * chol[j * m + k];
    if (dd < -1e-8 * scale) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_rankings: covariance is not positive semidefinite");
      goto done;
    }
    chol[j * m + j] = dd > 0 ? sqrt(dd) : 0.0;
    for (size_t i = j + 1; i < m; ++i) {
      double s = cov[i * m + j];
      for (size_t k = 0; k < j; ++k) s -= chol[i * m + k] * chol[j * m + k];
      chol[i * m + j] = chol[j * m + j] > 0 ? s / chol[j * m + j] : 0.0;
    }
  }
  {
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, seed);
    datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
    for (size_t b = 0; b < draws; ++b) {
      for (size_t k = 0; k < m; ++k) {
        st = datamunge_random_normal(&source, &z[k]);
        if (st != DATAMUNGE_OK) goto done;
      }
      d[0] = 0;
      for (size_t i = 0; i < m; ++i) {
        double s = mean[i];
        for (size_t k = 0; k <= i; ++k) s += chol[i * m + k] * z[k];
        d[i + 1] = s;
      }
      /* Insertion sort (stable for a strict weak order): an element preceding the front moves there,
       * otherwise it shifts down past its predecessors. */
      for (size_t i = 0; i < t; ++i) order[i] = i;
#define BEFORE(a, c) (larger_is_better ? d[a] > d[c] : d[a] < d[c])
      for (size_t i = 1; i < t; ++i) {
        const size_t v = order[i];
        if (BEFORE(v, order[0])) {
          for (size_t k = i; k > 0; --k) order[k] = order[k - 1];
          order[0] = v;
        } else {
          size_t k = i;
          for (; BEFORE(v, order[k - 1]); --k) order[k] = order[k - 1];
          order[k] = v;
        }
      }
#undef BEFORE
      for (size_t r = 0; r < t; ++r) counts[order[r] * t + r] += 1;
    }
  }
  for (size_t i = 0; i < t; ++i) {
    double c = 0;
    sucra[i] = 0.0;
    mean_rank[i] = 0.0;
    for (size_t r = 0; r < t; ++r) {
      const double pr = counts[i * t + r] / (double)draws;
      AT(probability, i, r) = pr;
      c += pr;
      AT(cumulative, i, r) = c;
      mean_rank[i] += pr * (double)(r + 1);
      if (r + 1 < t) sucra[i] += c / (double)(t - 1);
    }
  }
done:
  datamunge_free(mean);
  datamunge_free(cov);
  datamunge_free(chol);
  datamunge_free(counts);
  datamunge_free(z);
  datamunge_free(d);
  datamunge_free(order);
  return st;
}
