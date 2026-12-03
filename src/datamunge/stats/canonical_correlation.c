/** @file canonical_correlation.c
 *  @brief Orthogonal-score canonical correlation and sequential inference. */
#include <datamunge/stats/canonical_correlation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "canonical correlation: out of memory");
}

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }

static datamunge_status check_storage(size_t rows, size_t cols) {
  if (cols && rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "canonical correlation: dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "canonical correlation: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* Thin SVD of one centered and standardized view, reduced to estimable directions. */
typedef struct {
  long double* observations; /* n x rank */
  long double* variables;    /* p x rank */
  long double* singular_values;
  long double* scales; /* p */
  double* means;       /* p */
  size_t n, p, rank;
} View;

static void view_free(View* v) {
  datamunge_free(v->observations);
  datamunge_free(v->variables);
  datamunge_free(v->singular_values);
  datamunge_free(v->scales);
  datamunge_free(v->means);
  memset(v, 0, sizeof *v);
}

static datamunge_status decompose(datamunge_cmat_f64 data, long double tolerance, View* result) {
  const size_t n = data.rows, p = data.cols;
  memset(result, 0, sizeof *result);
  DATAMUNGE_TRY(check_storage(n, p));
  const size_t k = n < p ? n : p;
  long double* centered = lalloc(n * p);
  long double* U = lalloc(n * k);
  long double* s = lalloc(k);
  long double* V = lalloc(p * k);
  result->scales = lalloc(p);
  result->means = dalloc(p);
  result->n = n;
  result->p = p;
  datamunge_status st = DATAMUNGE_OK;
  if (!centered || !U || !s || !V || !result->scales || !result->means) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    const long double origin = (long double)AT(data, 0, j);
    long double offset = 0;
    for (size_t i = 0; i < n; ++i) {
      centered[i * p + j] = AT(data, i, j) - origin;
      offset += centered[i * p + j];
    }
    offset /= n;
    if ((st = output(origin + offset, &result->means[j])) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) {
      centered[i * p + j] -= offset;
      result->scales[j] = hypotl(result->scales[j], centered[i * p + j]);
    }
    if (result->scales[j] > 0)
      for (size_t i = 0; i < n; ++i) centered[i * p + j] /= result->scales[j];
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(centered, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, k), s,
                               datamunge_mat_ld_of(V, p, k), &info);
  if (st != DATAMUNGE_OK) goto done;
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "canonical correlation: within-view factorization failed");
    goto done;
  }
  const size_t r = datamunge_linalg_SVDDecomposition_rank_ld(s, k, n, p, tolerance);
  const size_t rank = r < n - 1 ? r : n - 1;
  if (rank == 0) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "canonical correlation: a view has no centered variation");
    goto done;
  }
  result->rank = rank;
  result->observations = lalloc(n * rank);
  result->variables = lalloc(p * rank);
  result->singular_values = lalloc(rank);
  if (!result->observations || !result->variables || !result->singular_values) {
    st = no_memory();
    goto done;
  }
  for (size_t c = 0; c < rank; ++c) result->singular_values[c] = s[c];
  for (size_t c = 0; c < rank; ++c) {
    for (size_t i = 0; i < n; ++i) result->observations[i * rank + c] = U[i * k + c];
    for (size_t j = 0; j < p; ++j) result->variables[j * rank + c] = V[j * k + c];
  }
done:
  datamunge_free(centered);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  if (st != DATAMUNGE_OK) view_free(result);
  return st;
}

/* Completes the paired canonical coordinates (rows x cols, written to basis) when some
 * correlations are zero. */
static datamunge_status complete_rotation(const long double* selected, size_t rows, size_t cols, size_t active,
                                          long double* basis) {
  for (size_t i = 0; i < rows * cols; ++i) basis[i] = 0;
  for (size_t i = 0; i < rows; ++i)
    for (size_t k = 0; k < active; ++k) basis[i * cols + k] = selected[i * cols + k];
  for (size_t k = active; k < cols; ++k) {
    size_t best = 0;
    long double best_remainder = -1;
    for (size_t i = 0; i < rows; ++i) {
      long double remainder = 1;
      for (size_t j = 0; j < k; ++j) remainder -= basis[i * cols + j] * basis[i * cols + j];
      if (remainder > best_remainder) {
        best = i;
        best_remainder = remainder;
      }
    }
    basis[best * cols + k] = 1;
    /* Reorthogonalize to protect the unit-variance scores at a zero root. */
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t j = 0; j < k; ++j) {
        long double projection = 0;
        for (size_t i = 0; i < rows; ++i) projection += basis[i * cols + j] * basis[i * cols + k];
        for (size_t i = 0; i < rows; ++i) basis[i * cols + k] -= projection * basis[i * cols + j];
      }
    }
    long double norm = 0;
    for (size_t i = 0; i < rows; ++i) norm = hypotl(norm, basis[i * cols + k]);
    if (!(norm > 0))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "canonical correlation: failed to complete zero-correlation directions");
    for (size_t i = 0; i < rows; ++i) basis[i * cols + k] /= norm;
  }
  return DATAMUNGE_OK;
}

/* Coefficients (p x pairs), scores (n x pairs) and structure correlations (p x pairs). */
static datamunge_status rotate(const View* view, const long double* rotation, size_t pairs, double* weights,
                               double* scores_out, double* loadings) {
  const size_t n = view->n, p = view->p, rrows = view->rank;
  const long double variance = sqrtl((long double)(n - 1));
  long double* scores = lalloc(n * pairs);
  if (!scores) return no_memory();
  datamunge_status st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(view->observations, n, rrows),
                                                         datamunge_cmat_ld_of(rotation, rrows, pairs),
                                                         datamunge_mat_ld_of(scores, n, pairs));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < pairs; ++k) {
    for (size_t i = 0; i < n; ++i)
      if ((st = output(variance * scores[i * pairs + k], &scores_out[i * pairs + k])) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j) {
      if (view->scales[j] == 0) continue;
      long double weight = 0, loading = 0;
      for (size_t r = 0; r < rrows; ++r) {
        const long double coefficient = view->variables[j * rrows + r] * rotation[r * pairs + k];
        weight += coefficient / view->singular_values[r];
        loading += coefficient * view->singular_values[r];
      }
      if ((st = output(variance * weight / view->scales[j], &weights[j * pairs + k])) != DATAMUNGE_OK) goto done;
      const long double t = loading < -1.0L ? -1.0L : loading;
      loadings[j * pairs + k] = (double)(1.0L < t ? 1.0L : t);
    }
  }
done:
  datamunge_free(scores);
  return st;
}

static void flip(double* weights, double* scores, double* loadings, size_t p, size_t n, size_t pairs, size_t column) {
  for (size_t i = 0; i < p; ++i) weights[i * pairs + column] = -weights[i * pairs + column];
  for (size_t i = 0; i < n; ++i) scores[i * pairs + column] = -scores[i * pairs + column];
  for (size_t i = 0; i < p; ++i) loadings[i * pairs + column] = -loadings[i * pairs + column];
}

void datamunge_stats_CanonicalCorrelationFit_clear(datamunge_stats_CanonicalCorrelationFit* fit) {
  if (!fit) return;
  datamunge_free(fit->correlations);
  datamunge_free(fit->x_means);
  datamunge_free(fit->y_means);
  datamunge_free(fit->x_weights);
  datamunge_free(fit->y_weights);
  datamunge_free(fit->x_scores);
  datamunge_free(fit->y_scores);
  datamunge_free(fit->x_loadings);
  datamunge_free(fit->y_loadings);
  datamunge_free(fit->sequential_tests);
  memset(fit, 0, sizeof *fit);
}

static int all_finite(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

datamunge_status datamunge_stats_canonical_correlation(datamunge_cmat_f64 x, datamunge_cmat_f64 y,
                                                       double relative_tolerance,
                                                       datamunge_stats_CanonicalCorrelationFit* out) {
  memset(out, 0, sizeof *out);
  const size_t n = x.rows, p = x.cols, q = y.cols;
  if (n < 2 || n != y.rows || p == 0 || q == 0 || !(relative_tolerance >= 0 && relative_tolerance < 1) ||
      !all_finite(x) || !all_finite(y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "canonical correlation: incompatible views, tolerance or nonfinite observations");
  size_t largest = n;
  if (largest < p) largest = p;
  if (largest < q) largest = q;
  const long double floor_value = largest * (long double)DBL_EPSILON;
  const long double tolerance =
      floor_value < (long double)relative_tolerance ? (long double)relative_tolerance : floor_value;
  View first, second;
  memset(&second, 0, sizeof second);
  long double *transposed = NULL, *product = NULL, *U = NULL, *s = NULL, *V = NULL, *correlations = NULL;
  long double *rot1 = NULL, *rot2 = NULL;
  datamunge_status st = decompose(x, tolerance, &first);
  if (st != DATAMUNGE_OK) return st;
  if ((st = decompose(y, tolerance, &second)) != DATAMUNGE_OK) goto done;
  const size_t rx = first.rank, ry = second.rank;
  if ((st = check_storage(rx, ry)) != DATAMUNGE_OK) goto done;
  const size_t kk = rx < ry ? rx : ry;
  transposed = lalloc(rx * n);
  product = lalloc(rx * ry);
  U = lalloc(rx * kk);
  s = lalloc(kk);
  V = lalloc(ry * kk);
  correlations = lalloc(kk);
  rot1 = lalloc(rx * kk);
  rot2 = lalloc(ry * kk);
  if (!transposed || !product || !U || !s || !V || !correlations || !rot1 || !rot2) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_linalg_dense_transpose_ld(datamunge_cmat_ld_of(first.observations, n, rx),
                                                datamunge_mat_ld_of(transposed, rx, n))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(transposed, rx, n),
                                             datamunge_cmat_ld_of(second.observations, n, ry),
                                             datamunge_mat_ld_of(product, rx, ry))) != DATAMUNGE_OK)
    goto done;
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(product, rx, ry), 0.0L, 60, datamunge_mat_ld_of(U, rx, kk), s,
                                    datamunge_mat_ld_of(V, ry, kk), &info)) != DATAMUNGE_OK)
    goto done;
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "canonical correlation: cross-view factorization failed");
    goto done;
  }
  size_t active = 0;
  for (size_t k = 0; k < kk; ++k)
    if (s[k] > floor_value) ++active;
  for (size_t k = 0; k < active; ++k) correlations[k] = s[k] < 1.0L ? s[k] : 1.0L;

  out->pairs = kk;
  out->rows = n;
  out->x_cols = p;
  out->y_cols = q;
  out->correlations = dalloc(kk);
  out->x_weights = dalloc(p * kk);
  out->y_weights = dalloc(q * kk);
  out->x_scores = dalloc(n * kk);
  out->y_scores = dalloc(n * kk);
  out->x_loadings = dalloc(p * kk);
  out->y_loadings = dalloc(q * kk);
  if (!out->correlations || !out->x_weights || !out->y_weights || !out->x_scores || !out->y_scores ||
      !out->x_loadings || !out->y_loadings) {
    st = no_memory();
    goto done;
  }
  if ((st = complete_rotation(U, rx, kk, active, rot1)) != DATAMUNGE_OK) goto done;
  if ((st = rotate(&first, rot1, kk, out->x_weights, out->x_scores, out->x_loadings)) != DATAMUNGE_OK) goto done;
  if ((st = complete_rotation(V, ry, kk, active, rot2)) != DATAMUNGE_OK) goto done;
  if ((st = rotate(&second, rot2, kk, out->y_weights, out->y_scores, out->y_loadings)) != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < kk; ++k) {
    size_t index = 0;
    for (size_t j = 1; j < p; ++j)
      if (fabs(out->x_loadings[j * kk + k]) > fabs(out->x_loadings[index * kk + k])) index = j;
    if (out->x_loadings[index * kk + k] < 0) {
      flip(out->x_weights, out->x_scores, out->x_loadings, p, n, kk, k);
      flip(out->y_weights, out->y_scores, out->y_loadings, q, n, kk, k);
    }
  }
  for (size_t k = 0; k < kk; ++k) out->correlations[k] = (double)correlations[k];
  out->x_means = first.means;
  out->y_means = second.means;
  first.means = NULL;
  second.means = NULL;
  out->x_rank = rx;
  out->y_rank = ry;
  const double perfect = 1 - 32 * DBL_EPSILON;
  if (rx == p && ry == q && q <= n - 1 - p && correlations[0] < perfect) {
    out->sequential_tests =
        (datamunge_stats_CanonicalCorrelationTest*)datamunge_calloc(kk, sizeof(datamunge_stats_CanonicalCorrelationTest));
    if (!out->sequential_tests) {
      st = no_memory();
      goto done;
    }
    out->test_count = kk;
    const long double multiplier = n - 1 - ((long double)p + q + 1) / 2;
    long double log_lambda = 0;
    for (size_t k = kk; k-- > 0;) {
      log_lambda += log1pl(-correlations[k] * correlations[k]);
      const size_t df = (p - k) * (q - k);
      const double statistic = (double)(-multiplier * log_lambda);
      datamunge_stats_CanonicalCorrelationTest* t = &out->sequential_tests[k];
      t->first_component = k + 1;
      t->wilks_lambda = (double)expl(log_lambda);
      t->chi_squared = statistic;
      t->df = df;
      t->p_value = datamunge_stats_detail_chi_squared_test_survival(statistic, (double)df);
    }
  }
done:
  view_free(&first);
  view_free(&second);
  datamunge_free(transposed);
  datamunge_free(product);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(correlations);
  datamunge_free(rot1);
  datamunge_free(rot2);
  if (st != DATAMUNGE_OK) datamunge_stats_CanonicalCorrelationFit_clear(out);
  return st;
}
