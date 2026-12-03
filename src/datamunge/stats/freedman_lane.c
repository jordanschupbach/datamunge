/** @file freedman_lane.c
 *  @brief Partial F statistics and efficient fixed-design residual permutations. */
#include <datamunge/stats/freedman_lane.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Freedman–Lane: out of memory");
}

/* Copies source into columns start.. of target (n x width row-major), scaled to unit maximum. */
static datamunge_status copy_scaled_columns(long double* target, size_t width, size_t start, datamunge_cmat_f64 source) {
  for (size_t col = 0; col < source.cols; ++col) {
    long double scale = 0;
    for (size_t row = 0; row < source.rows; ++row) {
      const double value = AT(source, row, col);
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: design values must be finite");
      const long double a = fabsl((long double)value);
      scale = scale < a ? a : scale;
    }
    if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: design has a zero column");
    for (size_t row = 0; row < source.rows; ++row) target[row * width + start + col] = AT(source, row, col) / scale;
  }
  return DATAMUNGE_OK;
}

/* Orthonormal basis (n x p, written to basis) of a full-column-rank n x p design (n > p). */
static datamunge_status orthogonal_basis(const long double* design, size_t n, size_t p, long double* basis) {
  long double* s = (long double*)datamunge_calloc(p ? p : 1, sizeof(long double));
  long double* V = (long double*)datamunge_calloc((p * p) != 0 ? p * p : 1, sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!s || !V) {
    st = no_memory();
    goto done;
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(design, n, p), 0.0L, 60, datamunge_mat_ld_of(basis, n, p), s,
                               datamunge_mat_ld_of(V, p, p), &info);
  if (st != DATAMUNGE_OK) goto done;
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, -1.0L) != p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: rank-deficient design");
    goto done;
  }
  if (!info.converged) st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Freedman–Lane: design factorization did not converge");
done:
  datamunge_free(s);
  datamunge_free(V);
  return st;
}

/* Least squares residual of response on the orthonormal columns of basis (n x p) into result. */
static void residuals(const long double* response, size_t n, const long double* basis, size_t p, long double* result) {
  memcpy(result, response, n * sizeof *result);
  for (size_t col = 0; col < p; ++col) {
    long double coefficient = 0;
    for (size_t row = 0; row < n; ++row) coefficient += basis[row * p + col] * response[row];
    for (size_t row = 0; row < n; ++row) result[row] -= coefficient * basis[row * p + col];
  }
}

static long double sum_of_squares(const long double* v, size_t n) {
  long double s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + v[i] * v[i];
  return s;
}

typedef struct {
  const long double* reduced_basis;
  const long double* full_basis;
  size_t n, q, k, df_error;
  long double negligible;
  long double* work;
} Partial;

static long double partial_f(const Partial* c, const long double* y) {
  residuals(y, c->n, c->reduced_basis, c->q, c->work);
  const long double rss_reduced = sum_of_squares(c->work, c->n);
  residuals(y, c->n, c->full_basis, c->q + c->k, c->work);
  const long double rss_full = sum_of_squares(c->work, c->n);
  if (rss_reduced <= c->negligible * sum_of_squares(y, c->n)) return 0.0L;
  if (rss_full <= c->negligible * rss_reduced) return (long double)INFINITY;
  const long double gain = (rss_reduced - rss_full) / c->k;
  return (0.0L < gain ? gain : 0.0L) / (rss_full / c->df_error);
}

datamunge_status datamunge_stats_freedman_lane_test(const double* response, size_t n, datamunge_cmat_f64 nuisance,
                                                    datamunge_cmat_f64 tested, size_t draws,
                                                    datamunge_random_Source* rng,
                                                    datamunge_stats_HypothesisTestResult* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(response, n, 1));
  const size_t q = nuisance.cols, k = tested.cols;
  if (nuisance.rows != n || tested.rows != n || q >= n || k == 0 || k >= n - q || draws == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: invalid design dimensions or permutation count");
  const size_t p = q + k;
  long double* reduced = (long double*)datamunge_calloc((n * q) != 0 ? n * q : 1, sizeof(long double));
  long double* full = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* reduced_basis = (long double*)datamunge_calloc((n * q) != 0 ? n * q : 1, sizeof(long double));
  long double* full_basis = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* scaled = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* original = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* permuted = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* work = (long double*)datamunge_alloc(n * sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!reduced || !full || !reduced_basis || !full_basis || !scaled || !original || !permuted || !work) {
    st = no_memory();
    goto done;
  }
  if ((st = copy_scaled_columns(reduced, q, 0, nuisance)) != DATAMUNGE_OK) goto done;
  for (size_t row = 0; row < n; ++row)
    for (size_t col = 0; col < q; ++col) full[row * p + col] = reduced[row * q + col];
  if ((st = copy_scaled_columns(full, p, q, tested)) != DATAMUNGE_OK) goto done;
  if ((st = orthogonal_basis(reduced, n, q, reduced_basis)) != DATAMUNGE_OK) goto done;
  if ((st = orthogonal_basis(full, n, p, full_basis)) != DATAMUNGE_OK) goto done;

  long double scale = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double a = fabsl((long double)response[i]);
    scale = scale < a ? a : scale;
  }
  if (scale == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: no reduced-model residual variation");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) scaled[i] = (long double)response[i] / scale;

  residuals(scaled, n, reduced_basis, q, original);
  const size_t df_error = n - q - k;
  const long double roundoff = 64 * LDBL_EPSILON * n;
  const long double negligible = roundoff * roundoff;
  if (sum_of_squares(original, n) <= negligible * sum_of_squares(scaled, n)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freedman–Lane: no reduced-model residual variation");
    goto done;
  }
  const Partial ctx = {reduced_basis, full_basis, n, q, k, df_error, negligible, work};
  const long double observed = partial_f(&ctx, original);
  const long double cutoff = isinf(observed) ? observed : observed - roundoff * (1.0L < observed ? observed : 1.0L);
  memcpy(permuted, original, n * sizeof *permuted);
  size_t extreme = 0;
  for (size_t draw = 0; draw < draws; ++draw) {
    for (size_t remaining = n; remaining > 1; --remaining) {
      uint64_t choice = 0;
      if ((st = datamunge_random_uniform_u64(rng, 0, (uint64_t)(remaining - 1), &choice)) != DATAMUNGE_OK) goto done;
      const long double t = permuted[remaining - 1];
      permuted[remaining - 1] = permuted[(size_t)choice];
      permuted[(size_t)choice] = t;
    }
    extreme += partial_f(&ctx, permuted) >= cutoff;
  }
  datamunge_stats_HypothesisTestResult_clear(out);
  out->statistic = (double)observed;
  out->parameter1 = (double)k;
  out->parameter2 = (double)df_error;
  out->p_value = (double)((1.0L + extreme) / (1.0L + draws));
  out->alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  st = datamunge_stats_HypothesisTestResult_set_method(out, datamunge_text_of("Freedman–Lane partial F permutation test"));
done:
  datamunge_free(reduced);
  datamunge_free(full);
  datamunge_free(reduced_basis);
  datamunge_free(full_basis);
  datamunge_free(scaled);
  datamunge_free(original);
  datamunge_free(permuted);
  datamunge_free(work);
  return st;
}
