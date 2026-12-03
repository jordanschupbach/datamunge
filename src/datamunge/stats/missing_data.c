/** @file missing_data.c
 *  @brief Pattern-grouped EM for the multivariate normal and Little's MCAR statistic. */
#include <datamunge/stats/missing_data.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define TWO_PI 6.283185307179586 /* 2 * std::numbers::pi */

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "missing data: out of memory");
}

void datamunge_stats_MissingPatterns_clear(datamunge_stats_MissingPatterns* p) {
  if (!p) return;
  datamunge_free(p->observed);
  datamunge_free(p->starts);
  datamunge_free(p->rows);
  memset(p, 0, sizeof *p);
}

/* qsort has no context argument: rows are sorted through an index array of (mask pointer, row). */
typedef struct {
  const unsigned char* mask;
  size_t cols, row;
} RowKey;

static int rowkey_cmp(const void* pa, const void* pb) {
  const RowKey* a = (const RowKey*)pa;
  const RowKey* b = (const RowKey*)pb;
  const int c = memcmp(a->mask, b->mask, a->cols);
  if (c) return c;
  return a->row < b->row ? -1 : (b->row < a->row ? 1 : 0);
}

typedef struct {
  size_t first_row, count_observed, begin, end;
} Group;

static int group_first_cmp(const void* pa, const void* pb) {
  const Group* a = (const Group*)pa;
  const Group* b = (const Group*)pb;
  return a->first_row < b->first_row ? -1 : (b->first_row < a->first_row ? 1 : 0);
}

/* Stable sort by decreasing observed count = sort by (count desc, first appearance asc). */
static int group_count_cmp(const void* pa, const void* pb) {
  const Group* a = (const Group*)pa;
  const Group* b = (const Group*)pb;
  if (a->count_observed != b->count_observed) return a->count_observed > b->count_observed ? -1 : 1;
  return group_first_cmp(pa, pb);
}

datamunge_status datamunge_stats_missing_patterns(datamunge_cmat_f64 data, datamunge_stats_MissingPatterns* out) {
  memset(out, 0, sizeof *out);
  const size_t n = data.rows, p = data.cols;
  if (n == 0 || p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing_patterns: empty data");
  unsigned char* masks = (unsigned char*)datamunge_alloc(n * p);
  RowKey* keys = (RowKey*)datamunge_alloc(n * sizeof(RowKey));
  Group* groups = (Group*)datamunge_alloc(n * sizeof(Group));
  datamunge_status st = DATAMUNGE_OK;
  if (!masks || !keys || !groups) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < p; ++j) {
      const double v = AT(data, i, j);
      if (isinf(v)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing_patterns: values must be finite or NaN");
        goto done;
      }
      masks[i * p + j] = !isnan(v);
    }
    keys[i].mask = masks + i * p;
    keys[i].cols = p;
    keys[i].row = i;
  }
  qsort(keys, n, sizeof *keys, rowkey_cmp);
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i == 0 || memcmp(keys[i].mask, keys[i - 1].mask, p) != 0) {
      if (count) groups[count - 1].end = i;
      groups[count].first_row = keys[i].row;
      groups[count].begin = i;
      size_t observed = 0;
      for (size_t j = 0; j < p; ++j) observed += keys[i].mask[j];
      groups[count].count_observed = observed;
      ++count;
    }
  }
  groups[count - 1].end = n;
  qsort(groups, count, sizeof *groups, group_count_cmp);
  out->count = count;
  out->cols = p;
  out->observed = (unsigned char*)datamunge_alloc(count * p);
  out->starts = (size_t*)datamunge_alloc((count + 1) * sizeof(size_t));
  out->rows = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!out->observed || !out->starts || !out->rows) {
    st = no_memory();
    goto done;
  }
  size_t at = 0;
  for (size_t g = 0; g < count; ++g) {
    memcpy(out->observed + g * p, keys[groups[g].begin].mask, p);
    out->starts[g] = at;
    for (size_t k = groups[g].begin; k < groups[g].end; ++k) out->rows[at++] = keys[k].row;
  }
  out->starts[count] = at;
done:
  datamunge_free(masks);
  datamunge_free(keys);
  datamunge_free(groups);
  if (st != DATAMUNGE_OK) datamunge_stats_MissingPatterns_clear(out);
  return st;
}

/* Observed (obs) and missing (mis) indices of pattern g; returns the observed count. */
static size_t split(const datamunge_stats_MissingPatterns* pats, size_t g, size_t* obs, size_t* mis, size_t* nmis) {
  size_t no = 0, nm = 0;
  for (size_t j = 0; j < pats->cols; ++j) {
    if (pats->observed[g * pats->cols + j])
      obs[no++] = j;
    else
      mis[nm++] = j;
  }
  *nmis = nm;
  return no;
}

/* Cholesky factor L (k x k, zeroed first) of sigma restricted to idx. */
static datamunge_status factor(const double* sigma, size_t p, const size_t* idx, size_t k, double* block, double* L) {
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b) block[a * k + b] = sigma[idx[a] * p + idx[b]];
  for (size_t a = 0; a < k * k; ++a) L[a] = 0;
  int ok = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(block, k, k), datamunge_mat_f64_of(L, k, k), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "em_multivariate_normal: singular covariance of observed variables");
  return DATAMUNGE_OK;
}

static datamunge_status solve(const double* L, size_t k, const double* b, double* x) {
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, k, k), 1, datamunge_cvec_f64_of(b, k),
                                                          datamunge_vec_f64_of(x, k));
}

/* Scratch buffers sized for p variables. */
typedef struct {
  size_t *obs, *mis;
  double *block, *L, *d, *s, *B, *C, *col, *xhat;
} Work;

static void work_free(Work* w) {
  datamunge_free(w->obs);
  datamunge_free(w->mis);
  datamunge_free(w->block);
  datamunge_free(w->L);
  datamunge_free(w->d);
  datamunge_free(w->s);
  datamunge_free(w->B);
  datamunge_free(w->C);
  datamunge_free(w->col);
  datamunge_free(w->xhat);
}

static datamunge_status work_alloc(Work* w, size_t p) {
  memset(w, 0, sizeof *w);
  w->obs = (size_t*)datamunge_alloc(p * sizeof(size_t));
  w->mis = (size_t*)datamunge_alloc(p * sizeof(size_t));
  w->block = (double*)datamunge_alloc(p * p * sizeof(double));
  w->L = (double*)datamunge_alloc(p * p * sizeof(double));
  w->d = (double*)datamunge_alloc(p * sizeof(double));
  w->s = (double*)datamunge_alloc(p * sizeof(double));
  w->B = (double*)datamunge_alloc(p * p * sizeof(double));
  w->C = (double*)datamunge_alloc(p * p * sizeof(double));
  w->col = (double*)datamunge_alloc(p * sizeof(double));
  w->xhat = (double*)datamunge_alloc(p * sizeof(double));
  if (!w->obs || !w->mis || !w->block || !w->L || !w->d || !w->s || !w->B || !w->C || !w->col || !w->xhat) {
    work_free(w);
    return no_memory();
  }
  return DATAMUNGE_OK;
}

static datamunge_status log_likelihood(datamunge_cmat_f64 data, const datamunge_stats_MissingPatterns* pats,
                                       const double* mu, const double* sigma, Work* w, double* out) {
  const size_t p = pats->cols;
  double ll = 0;
  for (size_t g = 0; g < pats->count; ++g) {
    size_t nmis;
    const size_t no = split(pats, g, w->obs, w->mis, &nmis);
    if (no == 0) continue;
    DATAMUNGE_TRY(factor(sigma, p, w->obs, no, w->block, w->L));
    double logdet = 0;
    for (size_t a = 0; a < no; ++a) logdet += 2 * log(w->L[a * no + a]);
    for (size_t r = pats->starts[g]; r < pats->starts[g + 1]; ++r) {
      const size_t i = pats->rows[r];
      for (size_t a = 0; a < no; ++a) w->d[a] = AT(data, i, w->obs[a]) - mu[w->obs[a]];
      DATAMUNGE_TRY(solve(w->L, no, w->d, w->s));
      double q = 0;
      for (size_t a = 0; a < no; ++a) q += w->d[a] * w->s[a];
      ll -= 0.5 * ((double)no * log(TWO_PI) + logdet + q);
    }
  }
  *out = ll;
  return DATAMUNGE_OK;
}

static datamunge_status em(datamunge_cmat_f64 data, const datamunge_stats_MissingPatterns* pats,
                           const datamunge_stats_MvnEmOptions* options, datamunge_stats_MvnEmResult* r, double* mean,
                           double* covariance, Work* w) {
  const size_t p = data.cols;
  memset(r, 0, sizeof *r);
  for (size_t g = 0; g < pats->count; ++g) {
    size_t observed = 0;
    for (size_t j = 0; j < p; ++j) observed += pats->observed[g * p + j];
    if (observed > 0) {
      r->cases += pats->starts[g + 1] - pats->starts[g];
      ++r->patterns;
    }
  }
  if (r->cases < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "em_multivariate_normal: need at least two cases with observed values");
  double* mu = (double*)datamunge_calloc(p, sizeof(double));
  double* count = (double*)datamunge_calloc(p, sizeof(double));
  double* sigma = (double*)datamunge_calloc(p * p, sizeof(double));
  double* t1 = (double*)datamunge_calloc(p, sizeof(double));
  double* t2 = (double*)datamunge_calloc(p * p, sizeof(double));
  double* next_mu = (double*)datamunge_calloc(p, sizeof(double));
  double* next_sigma = (double*)datamunge_calloc(p * p, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!mu || !count || !sigma || !t1 || !t2 || !next_mu || !next_sigma) {
    st = no_memory();
    goto done;
  }
  /* Available-case start. */
  for (size_t i = 0; i < data.rows; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isnan(AT(data, i, j))) {
        mu[j] += AT(data, i, j);
        count[j] += 1;
      }
  for (size_t j = 0; j < p; ++j) {
    if (count[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "em_multivariate_normal: a variable has no observed values");
      goto done;
    }
    mu[j] /= count[j];
  }
  for (size_t i = 0; i < data.rows; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isnan(AT(data, i, j))) sigma[j * p + j] += (AT(data, i, j) - mu[j]) * (AT(data, i, j) - mu[j]) / count[j];
  for (size_t j = 0; j < p; ++j)
    if (!(sigma[j * p + j] > 0)) sigma[j * p + j] = 1; /* a single observed value: any positive start */
  const double n = (double)r->cases;
  double previous_change = 0;
  for (;;) {
    for (size_t j = 0; j < p; ++j) t1[j] = 0;
    for (size_t j = 0; j < p * p; ++j) t2[j] = 0;
    for (size_t g = 0; g < pats->count; ++g) {
      size_t nm;
      const size_t no = split(pats, g, w->obs, w->mis, &nm);
      if (no == 0) continue;
      if ((st = factor(sigma, p, w->obs, no, w->block, w->L)) != DATAMUNGE_OK) goto done;
      /* Regression of missing on observed: B = S_MO S_OO^{-1}; conditional covariance S_MM - B S_OM. */
      for (size_t m = 0; m < nm; ++m) {
        for (size_t a = 0; a < no; ++a) w->col[a] = sigma[w->obs[a] * p + w->mis[m]];
        if ((st = solve(w->L, no, w->col, w->s)) != DATAMUNGE_OK) goto done;
        for (size_t a = 0; a < no; ++a) w->B[m * no + a] = w->s[a];
      }
      for (size_t m = 0; m < nm; ++m)
        for (size_t q = 0; q < nm; ++q) {
          double v = sigma[w->mis[m] * p + w->mis[q]];
          for (size_t a = 0; a < no; ++a) v -= w->B[m * no + a] * sigma[w->obs[a] * p + w->mis[q]];
          w->C[m * nm + q] = v;
        }
      for (size_t j = 0; j < p; ++j) w->xhat[j] = 0;
      for (size_t r_ = pats->starts[g]; r_ < pats->starts[g + 1]; ++r_) {
        const size_t i = pats->rows[r_];
        for (size_t a = 0; a < no; ++a) w->xhat[w->obs[a]] = AT(data, i, w->obs[a]);
        for (size_t m = 0; m < nm; ++m) {
          double v = mu[w->mis[m]];
          for (size_t a = 0; a < no; ++a) v += w->B[m * no + a] * (AT(data, i, w->obs[a]) - mu[w->obs[a]]);
          w->xhat[w->mis[m]] = v;
        }
        for (size_t j = 0; j < p; ++j) {
          t1[j] += w->xhat[j];
          for (size_t k = 0; k <= j; ++k) t2[j * p + k] += w->xhat[j] * w->xhat[k];
        }
      }
      const double rows = (double)(pats->starts[g + 1] - pats->starts[g]);
      for (size_t m = 0; m < nm; ++m)
        for (size_t q = 0; q < nm; ++q)
          if (w->mis[q] <= w->mis[m]) t2[w->mis[m] * p + w->mis[q]] += rows * w->C[m * nm + q];
    }
    for (size_t j = 0; j < p; ++j) next_mu[j] = t1[j] / n;
    for (size_t j = 0; j < p; ++j)
      for (size_t k = 0; k <= j; ++k) next_sigma[j * p + k] = next_sigma[k * p + j] = t2[j * p + k] / n - next_mu[j] * next_mu[k];
    double change = 0;
    int small = 1;
    for (size_t j = 0; j < p; ++j) {
      const double d = fabs(next_mu[j] - mu[j]);
      change = change < d ? d : change;
      small = small && d <= options->tolerance * (1 + fabs(mu[j]));
      for (size_t k = 0; k <= j; ++k) {
        const double e = fabs(next_sigma[j * p + k] - sigma[j * p + k]);
        change = change < e ? e : change;
        small = small && e <= options->tolerance * (1 + fabs(sigma[j * p + k]));
      }
    }
    double* t = mu;
    mu = next_mu;
    next_mu = t;
    t = sigma;
    sigma = next_sigma;
    next_sigma = t;
    ++r->iterations;
    if (previous_change > 0 && change > 0) r->convergence_rate = change / previous_change;
    previous_change = change;
    if (small) {
      r->converged = 1;
      break;
    }
    if (r->iterations >= options->max_iterations) break;
  }
  memcpy(mean, mu, p * sizeof *mean);
  memcpy(covariance, sigma, p * p * sizeof *covariance);
  st = log_likelihood(data, pats, mu, sigma, w, &r->log_likelihood);
done:
  datamunge_free(mu);
  datamunge_free(count);
  datamunge_free(sigma);
  datamunge_free(t1);
  datamunge_free(t2);
  datamunge_free(next_mu);
  datamunge_free(next_sigma);
  return st;
}

datamunge_status datamunge_stats_em_multivariate_normal(datamunge_cmat_f64 data, const datamunge_stats_MvnEmOptions* options,
                                                        datamunge_stats_MvnEmResult* out, double* mean,
                                                        double* covariance) {
  datamunge_stats_MissingPatterns pats;
  DATAMUNGE_TRY(datamunge_stats_missing_patterns(data, &pats));
  Work w;
  datamunge_status st = work_alloc(&w, data.cols);
  if (st == DATAMUNGE_OK) {
    st = em(data, &pats, options, out, mean, covariance, &w);
    work_free(&w);
  }
  datamunge_stats_MissingPatterns_clear(&pats);
  return st;
}

datamunge_status datamunge_stats_little_mcar_test(datamunge_cmat_f64 data, const datamunge_stats_MvnEmOptions* options,
                                                  datamunge_stats_LittleMcarTest* out, double* mean, double* covariance) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_em_multivariate_normal(data, options, &out->fit, mean, covariance));
  datamunge_stats_MissingPatterns pats;
  DATAMUNGE_TRY(datamunge_stats_missing_patterns(data, &pats));
  const size_t p = data.cols;
  Work w;
  datamunge_status st = work_alloc(&w, p);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_MissingPatterns_clear(&pats);
    return st;
  }
  double observed_total = 0;
  for (size_t g = 0; g < pats.count; ++g) {
    size_t nm;
    const size_t no = split(&pats, g, w.obs, w.mis, &nm);
    if (no == 0) continue;
    ++out->patterns;
    observed_total += (double)no;
    if ((st = factor(covariance, p, w.obs, no, w.block, w.L)) != DATAMUNGE_OK) goto done;
    const size_t rows = pats.starts[g + 1] - pats.starts[g];
    for (size_t a = 0; a < no; ++a) w.d[a] = 0.0;
    for (size_t r = pats.starts[g]; r < pats.starts[g + 1]; ++r)
      for (size_t a = 0; a < no; ++a) w.d[a] += AT(data, pats.rows[r], w.obs[a]) / (double)rows;
    for (size_t a = 0; a < no; ++a) w.d[a] -= mean[w.obs[a]];
    if ((st = solve(w.L, no, w.d, w.s)) != DATAMUNGE_OK) goto done;
    double q = 0;
    for (size_t a = 0; a < no; ++a) q += w.d[a] * w.s[a];
    out->statistic += (double)rows * q;
  }
  out->df = observed_total - (double)p;
  if (!(out->df > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "little_mcar_test: need at least two missing-data patterns");
    goto done;
  }
  double cdf = 0;
  if ((st = datamunge_random_chi_squared_cdf(out->statistic, out->df, &cdf)) != DATAMUNGE_OK) goto done;
  out->p_value = 1 - cdf;
done:
  work_free(&w);
  datamunge_stats_MissingPatterns_clear(&pats);
  return st;
}

datamunge_status datamunge_stats_mvn_regression(const double* mean, size_t p, datamunge_cmat_f64 covariance,
                                                size_t response, const size_t* predictors, size_t predictor_count,
                                                datamunge_stats_MvnRegression* out, double* slopes) {
  memset(out, 0, sizeof *out);
  if (covariance.rows != p || covariance.cols != p || response >= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mvn_regression: mean, covariance and response index must agree");
  unsigned char* used = (unsigned char*)datamunge_calloc(p, 1);
  double* sxy = (double*)datamunge_calloc(predictor_count ? predictor_count : 1, sizeof(double));
  double* block = (double*)datamunge_calloc(predictor_count ? predictor_count * predictor_count : 1,
                                            sizeof(double));
  double* L = (double*)datamunge_calloc(predictor_count ? predictor_count * predictor_count : 1,
                                        sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!used || !sxy || !block || !L) {
    st = no_memory();
    goto done;
  }
  used[response] = 1;
  for (size_t a = 0; a < predictor_count; ++a) {
    const size_t j = predictors[a];
    if (j >= p || used[j]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "mvn_regression: predictors must be distinct, in range and not the response");
      goto done;
    }
    used[j] = 1;
  }
  for (size_t a = 0; a < predictor_count; ++a) sxy[a] = AT(covariance, predictors[a], response);
  if (predictor_count) {
    const size_t k = predictor_count;
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b) block[a * k + b] = AT(covariance, predictors[a], predictors[b]);
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(block, k, k), datamunge_mat_f64_of(L, k, k), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mvn_regression: singular predictor covariance");
      goto done;
    }
    if ((st = solve(L, k, sxy, slopes)) != DATAMUNGE_OK) goto done;
  }
  out->intercept = mean[response];
  out->residual_variance = AT(covariance, response, response);
  for (size_t a = 0; a < predictor_count; ++a) {
    out->intercept -= slopes[a] * mean[predictors[a]];
    out->residual_variance -= slopes[a] * sxy[a];
  }
  out->r_squared = AT(covariance, response, response) > 0 ? 1 - out->residual_variance / AT(covariance, response, response) : 0.0;
done:
  datamunge_free(used);
  datamunge_free(sxy);
  datamunge_free(block);
  datamunge_free(L);
  return st;
}
