/** @file multiple_imputation.c
 *  @brief MICE (pmm and norm), Rubin's rules, the pooled Wald test and tipping-point analysis. */
#include <datamunge/stats/multiple_imputation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/variates.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "multiple_imputation: out of memory");
}
static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }
static size_t* zalloc(size_t count) { return (size_t*)datamunge_calloc(count ? count : 1, sizeof(size_t)); }
static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

static datamunge_status cholesky(const double* a, size_t m, double* L, int* ok) {
  for (size_t i = 0; i < m * m; ++i) L[i] = 0.0;
  *ok = 0;
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, m, m), datamunge_mat_f64_of(L, m, m), ok);
}

static datamunge_status solve(const double* L, size_t m, int ok, const double* b, double* x) {
  for (size_t i = 0; i < m; ++i) x[i] = 0.0;
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), ok, datamunge_cvec_f64_of(b, m),
                                                          datamunge_vec_f64_of(x, m));
}

/* ---------------------------------------------------------------- donor pool
 * The pool is the `pool` donors nearest the target, ties to the lower index, in ascending order.
 * std::nth_element leaves the pool's membership among ties and its order unspecified, so the
 * C++ version's picks depended on libstdc++ (plans/c-port.md: unspecified standard-library
 * behaviour); this selection is stable and implementation-independent. */

static void swap_z(size_t* a, size_t* b) {
  const size_t t = *a;
  *a = *b;
  *b = t;
}

/* Stable merge sort of v[0..n) by key[v[i]] (scratch holds n entries). */
static void sort_by_key(size_t* v, size_t* scratch, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) scratch[k++] = key[v[j]] < key[v[i]] ? v[j++] : v[i++];
      while (i < mid) scratch[k++] = v[i++];
      while (j < hi) scratch[k++] = v[j++];
    }
    memcpy(v, scratch, n * sizeof *v);
  }
}

/* ---------------------------------------------------------------- MICE */

/* Inverse of a symmetric positive definite p x p matrix (a is modified by the ridge on failure). */
static datamunge_status spd_inverse(double* a, size_t p, double ridge, double* L, double* e, double* col, double* inv) {
  int ok = 0;
  datamunge_status st = cholesky(a, p, L, &ok);
  if (st != DATAMUNGE_OK) return st;
  if (!ok) {
    for (size_t j = 0; j < p; ++j) a[j * p + j] *= 1 + ridge;
    if ((st = cholesky(a, p, L, &ok)) != DATAMUNGE_OK) return st;
    if (!ok)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "mice_impute: singular regression (a column is constant among the observed cases)");
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < p; ++i) e[i] = 0.0;
    e[j] = 1;
    if ((st = solve(L, p, ok, e, col)) != DATAMUNGE_OK) return st;
    for (size_t i = 0; i < p; ++i) inv[i * p + j] = col[i];
  }
  return DATAMUNGE_OK;
}

typedef struct {
  size_t n, p;
  double *xtx, *xty, *v, *L, *e, *col, *z, *coef, *beta;
  double sigma;
} Norm;

/* Posterior draw of (beta, sigma) of y on design (n x p) over rows. */
static datamunge_status norm_draw(Norm* d, const double* design, const double* y, const size_t* rows, size_t count,
                                  double ridge, datamunge_random_Source* source) {
  const size_t p = d->p;
  for (size_t a = 0; a < p * p; ++a) d->xtx[a] = 0.0;
  for (size_t a = 0; a < p; ++a) d->xty[a] = 0.0;
  for (size_t r = 0; r < count; ++r) {
    const size_t i = rows[r];
    for (size_t a = 0; a < p; ++a) {
      d->xty[a] += design[i * p + a] * y[i];
      for (size_t b = 0; b < p; ++b) d->xtx[a * p + b] += design[i * p + a] * design[i * p + b];
    }
  }
  datamunge_status st = spd_inverse(d->xtx, p, ridge, d->L, d->e, d->col, d->v);
  if (st != DATAMUNGE_OK) return st;
  for (size_t a = 0; a < p; ++a) {
    d->coef[a] = 0.0;
    for (size_t b = 0; b < p; ++b) d->coef[a] += d->v[a * p + b] * d->xty[b];
  }
  double rss = 0;
  for (size_t r = 0; r < count; ++r) {
    const size_t i = rows[r];
    double fit = 0;
    for (size_t a = 0; a < p; ++a) fit += design[i * p + a] * d->coef[a];
    rss += (y[i] - fit) * (y[i] - fit);
  }
  const double dfr = (double)count - (double)p;
  const double df = dfr < 1.0 ? 1.0 : dfr;
  double chi = 0;
  if ((st = datamunge_random_chi_squared_variate(source, df, &chi)) != DATAMUNGE_OK) return st;
  d->sigma = sqrt(rss / chi);
  int ok = 0;
  if ((st = cholesky(d->v, p, d->L, &ok)) != DATAMUNGE_OK) return st;
  if (!ok)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "mice_impute: covariance of the regression coefficients is not positive definite");
  for (size_t a = 0; a < p; ++a)
    if ((st = datamunge_random_normal(source, &d->z[a])) != DATAMUNGE_OK) return st;
  memcpy(d->beta, d->coef, p * sizeof *d->beta);
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b <= a; ++b) d->beta[a] += d->L[a * p + b] * d->z[b] * d->sigma;
  return DATAMUNGE_OK;
}

void datamunge_stats_MiceResult_clear(datamunge_stats_MiceResult* r) {
  if (!r) return;
  datamunge_free(r->completed);
  datamunge_free(r->chain_means);
  datamunge_free(r->incomplete_columns);
  memset(r, 0, sizeof *r);
}

static datamunge_status draw_index(datamunge_random_Source* source, size_t upper, size_t* out) {
  uint64_t u = 0;
  const datamunge_status st = datamunge_random_uniform_u64(source, 0, upper, &u);
  *out = (size_t)u;
  return st;
}

datamunge_status datamunge_stats_mice_impute(datamunge_cmat_f64 data, datamunge_random_Source* source,
                                             const datamunge_stats_MiceOptions* options, datamunge_stats_MiceResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = data.rows, p = data.cols;
  if (n == 0 || p == 0) return invalid("mice_impute: empty data");
  if (options->imputations == 0 || options->iterations == 0 || options->donors == 0)
    return invalid("mice_impute: imputations, iterations and donors must be positive");
  if ((options->methods_size != 0 && options->methods_size != p) || (options->shift_size != 0 && options->shift_size != p))
    return invalid("mice_impute: methods and shift need one entry per column");
  if (options->shift_rows_size != 0 && options->shift_rows_size != n)
    return invalid("mice_impute: shift_rows needs one entry per row");
  size_t* observed = zalloc(n * p);
  size_t* missing = zalloc(n * p);
  size_t* obs_count = zalloc(p);
  size_t* miss_count = zalloc(p);
  double* design = dalloc(n * p);
  double* y = dalloc(n);
  size_t* donors = zalloc(n);
  double* yhat = dalloc(n);
  double* key = dalloc(n);
  size_t* order = zalloc(n);
  size_t* sort_scratch = zalloc(n);
  Norm d;
  memset(&d, 0, sizeof d);
  d.n = n;
  d.p = p;
  d.xtx = dalloc(p * p);
  d.xty = dalloc(p);
  d.v = dalloc(p * p);
  d.L = dalloc(p * p);
  d.e = dalloc(p);
  d.col = dalloc(p);
  d.z = dalloc(p);
  d.coef = dalloc(p);
  d.beta = dalloc(p);
  datamunge_status st = DATAMUNGE_OK;
  if (!observed || !missing || !obs_count || !miss_count || !design || !y || !donors || !yhat || !key || !order || !sort_scratch ||
      !d.xtx || !d.xty || !d.v || !d.L || !d.e || !d.col || !d.z || !d.coef || !d.beta) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) {
      const double v = AT(data, i, j);
      if (isinf(v)) {
        st = invalid("mice_impute: values must be finite or NaN");
        goto done;
      }
      if (isnan(v))
        missing[j * n + miss_count[j]++] = i;
      else
        observed[j * n + obs_count[j]++] = i;
    }
    if (obs_count[j] == 0) {
      st = invalid("mice_impute: a column has no observed values");
      goto done;
    }
    if (options->shift_size != 0 && !isfinite(options->shift[j])) {
      st = invalid("mice_impute: shifts must be finite");
      goto done;
    }
  }
  const size_t M = options->imputations, iters = options->iterations;
  out->incomplete_columns = zalloc(p);
  out->completed = dalloc(M * n * p);
  out->chain_means = dalloc(M * iters * p);
  if (!out->incomplete_columns || !out->completed || !out->chain_means) {
    st = no_memory();
    goto done;
  }
  out->imputations = M;
  out->rows = n;
  out->cols = p;
  out->iterations = iters;
  for (size_t j = 0; j < p; ++j)
    if (miss_count[j] != 0) out->incomplete_columns[out->incomplete_count++] = j;
  for (size_t m = 0; m < M; ++m) {
    double* x = out->completed + m * n * p;
    double* chain = out->chain_means + m * iters * p;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < p; ++j) x[i * p + j] = AT(data, i, j);
    for (size_t c = 0; c < out->incomplete_count; ++c) {
      const size_t j = out->incomplete_columns[c];
      for (size_t r = 0; r < miss_count[j]; ++r) {
        size_t pick = 0;
        if ((st = draw_index(source, obs_count[j] - 1, &pick)) != DATAMUNGE_OK) goto done;
        x[missing[j * n + r] * p + j] = AT(data, observed[j * n + pick], j);
      }
    }
    for (size_t a = 0; a < iters * p; ++a) chain[a] = NAN;
    for (size_t it = 0; it < iters; ++it) {
      for (size_t c = 0; c < out->incomplete_count; ++c) {
        const size_t j = out->incomplete_columns[c];
        for (size_t i = 0; i < n; ++i) {
          design[i * p] = 1;
          size_t cc = 1;
          for (size_t k = 0; k < p; ++k)
            if (k != j) design[i * p + cc++] = x[i * p + k];
          y[i] = x[i * p + j];
        }
        if ((st = norm_draw(&d, design, y, observed + j * n, obs_count[j], options->ridge, source)) != DATAMUNGE_OK)
          goto done;
        const datamunge_stats_ImputationMethod method =
            options->methods_size == 0 ? DATAMUNGE_STATS_IMPUTATION_PMM : options->methods[j];
        const double column_shift = options->shift_size == 0 ? 0.0 : options->shift[j];
        const size_t* miss = missing + j * n;
        if (method == DATAMUNGE_STATS_IMPUTATION_NORM) {
          for (size_t r = 0; r < miss_count[j]; ++r) {
            const size_t i = miss[r];
            double s = 0;
            for (size_t a = 0; a < p; ++a) s += design[i * p + a] * d.beta[a];
            double z = 0;
            if ((st = datamunge_random_normal(source, &z)) != DATAMUNGE_OK) goto done;
            const double shift = options->shift_rows_size == 0 || options->shift_rows[i] ? column_shift : 0.0;
            x[i * p + j] = s + d.sigma * z + shift;
          }
        } else {
          /* Type-1 matching: observed cases use the least-squares fit, missing ones the draw. */
          const size_t nd = obs_count[j];
          memcpy(donors, observed + j * n, nd * sizeof *donors);
          for (size_t k = nd; k > 1; --k) { /* random order breaks ties at random */
            size_t pick = 0;
            if ((st = draw_index(source, k - 1, &pick)) != DATAMUNGE_OK) goto done;
            swap_z(&donors[k - 1], &donors[pick]);
          }
          for (size_t k = 0; k < nd; ++k) {
            double s = 0;
            for (size_t a = 0; a < p; ++a) s += design[donors[k] * p + a] * d.coef[a];
            yhat[k] = s;
          }
          const size_t pool = nd < options->donors ? nd : options->donors;
          for (size_t r = 0; r < miss_count[j]; ++r) {
            const size_t i = miss[r];
            double target = 0;
            for (size_t a = 0; a < p; ++a) target += design[i * p + a] * d.beta[a];
            for (size_t k = 0; k < nd; ++k) {
              order[k] = k;
              key[k] = fabs(yhat[k] - target);
            }
            sort_by_key(order, sort_scratch, nd, key);
            size_t slot = 0;
            if ((st = draw_index(source, pool - 1, &slot)) != DATAMUNGE_OK) goto done;
            const size_t pick = order[slot];
            const double shift = options->shift_rows_size == 0 || options->shift_rows[i] ? column_shift : 0.0;
            x[i * p + j] = y[donors[pick]] + shift;
          }
        }
        double mean = 0;
        for (size_t r = 0; r < miss_count[j]; ++r) mean += x[miss[r] * p + j] / (double)miss_count[j];
        chain[it * p + j] = mean;
      }
    }
  }
done:
  datamunge_free(observed);
  datamunge_free(missing);
  datamunge_free(obs_count);
  datamunge_free(miss_count);
  datamunge_free(design);
  datamunge_free(y);
  datamunge_free(donors);
  datamunge_free(yhat);
  datamunge_free(key);
  datamunge_free(order);
  datamunge_free(sort_scratch);
  datamunge_free(d.xtx);
  datamunge_free(d.xty);
  datamunge_free(d.v);
  datamunge_free(d.L);
  datamunge_free(d.e);
  datamunge_free(d.col);
  datamunge_free(d.z);
  datamunge_free(d.coef);
  datamunge_free(d.beta);
  if (st != DATAMUNGE_OK) datamunge_stats_MiceResult_clear(out);
  return st;
}

/* ---------------------------------------------------------------- Rubin's rules */

void datamunge_stats_RubinPooling_clear(datamunge_stats_RubinPooling* r) {
  if (!r) return;
  datamunge_free(r->parameters);
  datamunge_free(r->estimate);
  datamunge_free(r->within);
  datamunge_free(r->between);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_pool_rubin(const double* const* estimates, const size_t* estimate_sizes, size_t m,
                                            const datamunge_cmat_f64* covariances, size_t covariance_count,
                                            double complete_df, double confidence, datamunge_stats_RubinPooling* out) {
  memset(out, 0, sizeof *out);
  if (m < 2 || covariance_count != m)
    return invalid("pool_rubin: need at least two imputations with one covariance each");
  if (!(complete_df > 0) || !(confidence > 0 && confidence < 1))
    return invalid("pool_rubin: complete-data df must be positive and confidence in (0, 1)");
  const size_t k = estimate_sizes[0];
  if (k == 0) return invalid("pool_rubin: need at least one parameter");
  for (size_t i = 0; i < m; ++i) {
    if (estimate_sizes[i] != k || covariances[i].rows != k || covariances[i].cols != k)
      return invalid("pool_rubin: estimates and covariances must have matching sizes");
    for (size_t a = 0; a < k; ++a) {
      if (!isfinite(estimates[i][a])) return invalid("pool_rubin: estimates must be finite");
      for (size_t b = 0; b < k; ++b)
        if (!isfinite(AT(covariances[i], a, b))) return invalid("pool_rubin: covariances must be finite");
    }
  }
  const double md = (double)m;
  out->parameters = (datamunge_stats_PooledEstimate*)datamunge_calloc(k, sizeof(datamunge_stats_PooledEstimate));
  out->estimate = dalloc(k);
  out->within = dalloc(k * k);
  out->between = dalloc(k * k);
  if (!out->parameters || !out->estimate || !out->within || !out->between) {
    datamunge_stats_RubinPooling_clear(out);
    return no_memory();
  }
  out->imputations = m;
  out->complete_df = complete_df;
  for (size_t i = 0; i < m; ++i)
    for (size_t a = 0; a < k; ++a) {
      out->estimate[a] += estimates[i][a] / md;
      for (size_t b = 0; b < k; ++b) out->within[a * k + b] += AT(covariances[i], a, b) / md;
    }
  for (size_t i = 0; i < m; ++i)
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b)
        out->between[a * k + b] += (estimates[i][a] - out->estimate[a]) * (estimates[i][b] - out->estimate[b]) / (md - 1);
  for (size_t a = 0; a < k; ++a) {
    datamunge_stats_PooledEstimate e;
    memset(&e, 0, sizeof e);
    e.estimate = out->estimate[a];
    e.within = out->within[a * k + a];
    e.between = out->between[a * k + a];
    e.total = e.within + (1 + 1 / md) * e.between;
    e.standard_error = sqrt(e.total);
    e.riv = (1 + 1 / md) * e.between / e.within;
    e.lambda = (1 + 1 / md) * e.between / e.total;
    const double old = (md - 1) / (e.lambda * e.lambda);
    if (isinf(complete_df)) {
      e.df = old;
    } else {
      const double tmp = (1 - e.lambda) * (1 + complete_df) * complete_df;
      e.df = (md - 1) * tmp / ((complete_df + 3) * (md - 1) + e.lambda * e.lambda * tmp);
    }
    e.fmi = (e.riv + 2 / (e.df + 3)) / (e.riv + 1);
    e.t_value = e.estimate / e.standard_error;
    const double df = 1e10 < e.df ? 1e10 : e.df;
    double cdf = 0, q = 0;
    datamunge_status st = datamunge_random_student_t_cdf(fabs(e.t_value), df, &cdf);
    if (st == DATAMUNGE_OK) st = datamunge_random_student_t_quantile(0.5 + confidence / 2, df, &q);
    if (st != DATAMUNGE_OK) {
      datamunge_stats_RubinPooling_clear(out);
      return st;
    }
    e.p_value = 2 * (1 - cdf);
    e.lower = e.estimate - q * e.standard_error;
    e.upper = e.estimate + q * e.standard_error;
    out->parameters[a] = e;
    out->parameters_count = a + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pooled_wald_test(const double* estimate, const double* within, const double* between,
                                                  size_t p, size_t imputations, double complete_df,
                                                  const size_t* indices, size_t k, datamunge_stats_PooledWaldTest* out) {
  memset(out, 0, sizeof *out);
  if (k == 0 || imputations < 2)
    return invalid("pooled_wald_test: need a pooling result and at least one parameter");
  unsigned char* seen = (unsigned char*)datamunge_calloc(p ? p : 1, 1);
  if (!seen) return no_memory();
  for (size_t a = 0; a < k; ++a) {
    const size_t j = indices[a];
    if (j >= p || seen[j]) {
      datamunge_free(seen);
      return invalid("pooled_wald_test: indices must be distinct and in range");
    }
    seen[j] = 1;
  }
  datamunge_free(seen);
  double* u = dalloc(k * k);
  double* b = dalloc(k * k);
  double* q = dalloc(k);
  double* L = dalloc(k * k);
  double* col = dalloc(k);
  double* s = dalloc(k);
  datamunge_status st = DATAMUNGE_OK;
  if (!u || !b || !q || !L || !col || !s) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < k; ++a) {
    q[a] = estimate[indices[a]];
    for (size_t c = 0; c < k; ++c) {
      u[a * k + c] = within[indices[a] * p + indices[c]];
      b[a * k + c] = between[indices[a] * p + indices[c]];
    }
  }
  int ok = 0;
  if ((st = cholesky(u, k, L, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "pooled_wald_test: singular within-imputation covariance");
    goto done;
  }
  const double md = (double)imputations, kd = (double)k;
  double trace = 0;
  for (size_t c = 0; c < k; ++c) { /* tr(B U^{-1}) = sum_c (U^{-1} B)_{cc} */
    for (size_t a = 0; a < k; ++a) col[a] = b[a * k + c];
    if ((st = solve(L, k, ok, col, s)) != DATAMUNGE_OK) goto done;
    trace += s[c];
  }
  out->riv = (1 + 1 / md) * trace / kd;
  if ((st = solve(L, k, ok, q, s)) != DATAMUNGE_OK) goto done;
  double quad = 0;
  for (size_t a = 0; a < k; ++a) quad += q[a] * s[a];
  out->statistic = quad / (1 + out->riv) / kd;
  out->df1 = kd;
  const double tt = kd * (md - 1), r = out->riv;
  if (isfinite(complete_df)) {
    const double a = r * tt / (tt - 2), vstar = (complete_df + 1) / (complete_df + 3) * complete_df;
    const double c0 = 1 / (tt - 4), c1 = vstar - 2 * (1 + a), c2 = vstar - 4 * (1 + a);
    const double z = 1 / c2 + c0 * (a * a * c1 / ((1 + a) * (1 + a) * c2)) +
                     c0 * (8 * a * a * c1 / ((1 + a) * c2 * c2) + 4 * a * a / ((1 + a) * c2)) +
                     c0 * (4 * a * a / (c2 * c1) + 16 * a * a * c1 / (c2 * c2 * c2)) + c0 * (8 * a * a / (c2 * c2));
    out->df2 = 4 + 1 / z;
  } else if (tt > 4) {
    out->df2 = 4 + (tt - 4) * pow(1 + (1 - 2 / tt) / r, 2);
  } else {
    out->df2 = tt * (1 + 1 / kd) * pow(1 + 1 / r, 2) / 2;
  }
  double cdf = 0;
  if ((st = datamunge_random_f_cdf(out->statistic, out->df1, 1e10 < out->df2 ? 1e10 : out->df2, &cdf)) != DATAMUNGE_OK)
    goto done;
  out->p_value = 1 - cdf;
done:
  datamunge_free(u);
  datamunge_free(b);
  datamunge_free(q);
  datamunge_free(L);
  datamunge_free(col);
  datamunge_free(s);
  if (st != DATAMUNGE_OK) memset(out, 0, sizeof *out);
  return st;
}

/* ---------------------------------------------------------------- tipping point */

void datamunge_stats_TippingPointResult_clear(datamunge_stats_TippingPointResult* r) {
  if (!r) return;
  datamunge_free(r->deltas);
  datamunge_free(r->results);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_tipping_point_analysis(datamunge_cmat_f64 data, datamunge_stats_ImputedAnalysis analysis,
                                                        void* user, const datamunge_stats_TippingPointOptions* options,
                                                        datamunge_stats_TippingPointResult* out) {
  memset(out, 0, sizeof *out);
  if (options->delta_count == 0 || options->column >= data.cols || !analysis)
    return invalid("tipping_point_analysis: need deltas, a valid column and an analysis");
  if (options->shifted_rows_size != 0 && options->shifted_rows_size != data.rows)
    return invalid("tipping_point_analysis: shifted_rows needs one entry per row");
  if (!(options->alpha > 0 && options->alpha < 1)) return invalid("tipping_point_analysis: alpha must lie in (0, 1)");
  const size_t K = options->delta_count;
  double* shift = dalloc(data.cols);
  out->deltas = dalloc(K);
  out->results = (datamunge_stats_PooledEstimate*)datamunge_calloc(K, sizeof(datamunge_stats_PooledEstimate));
  double** est = NULL;
  size_t* est_sizes = NULL;
  double** cov = NULL;
  datamunge_cmat_f64* cov_views = NULL;
  size_t slots = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!shift || !out->deltas || !out->results) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < K; ++r) {
    const double delta = options->deltas[r];
    if (!isfinite(delta)) {
      st = invalid("tipping_point_analysis: deltas must be finite");
      goto done;
    }
    datamunge_stats_MiceOptions mo = options->mice;
    for (size_t j = 0; j < data.cols; ++j) shift[j] = 0.0;
    shift[options->column] = delta;
    mo.shift = shift;
    mo.shift_size = data.cols;
    mo.shift_rows = options->shifted_rows;
    mo.shift_rows_size = options->shifted_rows_size;
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, options->seed);
    datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
    datamunge_stats_MiceResult imp;
    if ((st = datamunge_stats_mice_impute(data, &source, &mo, &imp)) != DATAMUNGE_OK) goto done;
    const size_t m = imp.imputations, n = imp.rows, p = imp.cols;
    if (m > slots) {
      for (size_t i = 0; i < slots; ++i) {
        datamunge_free(est[i]);
        datamunge_free(cov[i]);
      }
      datamunge_free(est);
      datamunge_free(est_sizes);
      datamunge_free(cov);
      datamunge_free(cov_views);
      est = (double**)datamunge_calloc(m, sizeof(double*));
      est_sizes = zalloc(m);
      cov = (double**)datamunge_calloc(m, sizeof(double*));
      cov_views = (datamunge_cmat_f64*)datamunge_calloc(m, sizeof(datamunge_cmat_f64));
      slots = m;
      if (!est || !est_sizes || !cov || !cov_views) {
        slots = 0;
        datamunge_stats_MiceResult_clear(&imp);
        st = no_memory();
        goto done;
      }
    }
    for (size_t i = 0; i < m && st == DATAMUNGE_OK; ++i) {
      datamunge_free(est[i]);
      datamunge_free(cov[i]);
      est[i] = cov[i] = NULL;
      size_t rows = 0, cols = 0;
      st = analysis(user, datamunge_cmat_f64_of(imp.completed + i * n * p, n, p), &est[i], &est_sizes[i], &cov[i], &rows,
                    &cols);
      if (st != DATAMUNGE_OK) break;
      cov_views[i] = datamunge_cmat_f64_of(cov[i], rows, cols);
      if (options->parameter >= est_sizes[i]) st = invalid("tipping_point_analysis: parameter index out of range");
    }
    datamunge_stats_MiceResult_clear(&imp);
    if (st != DATAMUNGE_OK) goto done;
    datamunge_stats_RubinPooling pooled;
    if ((st = datamunge_stats_pool_rubin((const double* const*)est, est_sizes, m, cov_views, m, options->complete_df,
                                         0.95, &pooled)) != DATAMUNGE_OK)
      goto done;
    out->deltas[r] = delta;
    out->results[r] = pooled.parameters[options->parameter];
    out->count = r + 1;
    datamunge_stats_RubinPooling_clear(&pooled);
  }
  {
    const int significant = out->results[0].p_value < options->alpha;
    const double sign = out->results[0].estimate;
    for (size_t k = 1; k < K; ++k) {
      const datamunge_stats_PooledEstimate* a = &out->results[k - 1];
      const datamunge_stats_PooledEstimate* b = &out->results[k];
      const double da = out->deltas[k - 1], db = out->deltas[k];
      if (!out->has_tipping_delta && (b->p_value < options->alpha) != significant) {
        const double pa = a->p_value, pb = b->p_value;
        const double f = pb != pa ? (options->alpha - pa) / (pb - pa) : 0.0;
        out->tipping_delta = da + f * (db - da);
        out->has_tipping_delta = 1;
      }
      if (!out->has_null_delta && sign != 0 && b->estimate * sign <= 0) {
        const double ea = a->estimate, eb = b->estimate;
        const double f = eb != ea ? ea / (ea - eb) : 0.0;
        out->null_delta = da + f * (db - da);
        out->has_null_delta = 1;
      }
    }
  }
done:
  for (size_t i = 0; i < slots; ++i) {
    datamunge_free(est[i]);
    datamunge_free(cov[i]);
  }
  datamunge_free(est);
  datamunge_free(est_sizes);
  datamunge_free(cov);
  datamunge_free(cov_views);
  datamunge_free(shift);
  if (st != DATAMUNGE_OK) datamunge_stats_TippingPointResult_clear(out);
  return st;
}
