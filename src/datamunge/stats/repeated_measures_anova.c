/** @file repeated_measures_anova.c
 *  @brief Univariate repeated-measures F tests for within-subject contrast spaces.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/repeated_measures_anova.h>

#include "linear_model_spaces.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/** @brief Row-major long double work matrix. */
typedef struct LdMat {
  long double* d;
  size_t r, c;
} LdMat;

static const char k_method[] = "repeated-measures ANOVA";

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "repeated-measures ANOVA: out of memory");
}

/** @brief Allocates a zeroed r x c matrix. */
static datamunge_status mat_new(LdMat* m, size_t r, size_t c) {
  m->r = r;
  m->c = c;
  m->d = (long double*)datamunge_calloc((r * c) != 0 ? r * c : 1, sizeof(long double));
  return m->d ? DATAMUNGE_OK : no_memory();
}

static void mat_free(LdMat* m) {
  datamunge_free(m->d);
  m->d = NULL;
}

static datamunge_mat_ld mv(LdMat m) { return datamunge_mat_ld_of(m.d, m.r, m.c); }
static datamunge_cmat_ld cv(LdMat m) { return datamunge_cmat_ld_of(m.d, m.r, m.c); }

/** @brief out = a * b (allocated). */
static datamunge_status mat_mul(LdMat a, LdMat b, LdMat* out) {
  if (a.c != b.r) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*: cols != rhs.rows");
  DATAMUNGE_TRY(mat_new(out, a.r, b.c));
  return datamunge_linalg_dense_matmul_ld(cv(a), cv(b), mv(*out));
}

/** @brief out = a^T (allocated). */
static datamunge_status mat_t(LdMat a, LdMat* out) {
  DATAMUNGE_TRY(mat_new(out, a.c, a.r));
  return datamunge_linalg_dense_transpose_ld(cv(a), mv(*out));
}

/** @brief out = a - b (allocated). */
static datamunge_status mat_sub(LdMat a, LdMat b, LdMat* out) {
  DATAMUNGE_TRY(mat_new(out, a.r, a.c));
  return datamunge_linalg_dense_sub_ld(cv(a), cv(b), mv(*out));
}

/** @brief Squared Frobenius norm, summed in storage order. */
static long double squared_norm(LdMat m) {
  long double s = 0.0L;
  for (size_t k = 0; k < m.r * m.c; ++k) s = s + m.d[k] * m.d[k];
  return s;
}

/** @brief Rejects a dense workspace of rows x columns long doubles that does not fit. */
static datamunge_status check_storage(size_t rows, size_t columns) {
  if (columns && rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "repeated-measures ANOVA: dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static int finite_matrix(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

/** @brief libstdc++-equivalent clamp: min(max(v, lo), hi). */
static long double clampl(long double v, long double lo, long double hi) {
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Orthonormal columns spanning the (centred) within-subject contrasts. */
static datamunge_status contrast_basis(datamunge_cmat_f64 contrasts, LdMat* out) {
  const size_t rows = contrasts.rows, cols = contrasts.cols;
  DATAMUNGE_TRY(check_storage(cols, rows));
  LdMat tr = {0}, U = {0}, V = {0};
  long double* s = NULL;
  datamunge_status st = mat_new(&tr, cols, rows);
  if (st != DATAMUNGE_OK) return st;
  for (size_t r = 0; r < rows; ++r) {
    long double peak = 0;
    for (size_t j = 0; j < cols; ++j) {
      const long double a = fabsl((long double)AT(contrasts, r, j));
      peak = peak < a ? a : peak;
    }
    if (peak == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeated-measures ANOVA: zero within-subject contrast");
      goto done;
    }
    long double sum = 0, magnitude = 0;
    for (size_t j = 0; j < cols; ++j) {
      const long double value = AT(contrasts, r, j) / peak;
      tr.d[j * rows + r] = value;
      sum += value;
      magnitude += fabsl(value);
    }
    if (fabsl(sum) > 64 * DBL_EPSILON * magnitude) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "repeated-measures ANOVA: within-subject contrast must sum to zero");
      goto done;
    }
    for (size_t j = 0; j < cols; ++j) tr.d[j * rows + r] -= sum / cols;
  }
  {
    const size_t k = cols < rows ? cols : rows;
    if ((st = mat_new(&U, cols, k)) != DATAMUNGE_OK || (st = mat_new(&V, rows, k)) != DATAMUNGE_OK) goto done;
    s = (long double*)datamunge_calloc(k ? k : 1, sizeof(long double));
    if (!s) {
      st = no_memory();
      goto done;
    }
    datamunge_linalg_SVDInfo info = {0, 0, 0};
    st = datamunge_linalg_svd_ld(cv(tr), 0.0L, 60, mv(U), s, mv(V), &info);
    if (st != DATAMUNGE_OK) goto done;
    if (!info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "repeated-measures ANOVA: within-subject contrast factorization failed");
      goto done;
    }
    if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, cols, rows, (long double)(cols * DBL_EPSILON)) != rows) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeated-measures ANOVA: aliased within-subject contrasts");
      goto done;
    }
    *out = U;
    U.d = NULL;
  }
done:
  mat_free(&tr);
  mat_free(&U);
  mat_free(&V);
  datamunge_free(s);
  return st;
}

/** @brief F reference distribution with both degrees of freedom multiplied by @p epsilon. */
static datamunge_status corrected(double f, double df1, double df2, long double epsilon,
                                  datamunge_stats_RepeatedMeasuresFTest* out) {
  const double scale = (double)epsilon;
  const double numerator = df1 * scale, denominator = df2 * scale;
  double p = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(f, numerator, denominator, &p));
  out->epsilon = scale;
  out->df_numerator = numerator;
  out->df_denominator = denominator;
  out->p_value = p;
  return DATAMUNGE_OK;
}

/** @brief Projects observations onto the tested effects; the residual cross-product gives epsilon. */
static datamunge_status test_effect(datamunge_cmat_f64 response, LdMat full, LdMat reduced, LdMat contrasts,
                                    datamunge_stats_RepeatedMeasuresANOVAResult* out) {
  const size_t n = response.rows, visits = response.cols, q = contrasts.c;
  DATAMUNGE_TRY(check_storage(n, q));
  DATAMUNGE_TRY(check_storage(q, q));
  LdMat full_t = {0}, coord = {0}, projected = {0}, tmp = {0}, fitted = {0}, residual = {0}, residual_t = {0},
        error = {0}, reduced_t = {0}, tmp2 = {0}, back = {0}, hypothesis = {0};
  datamunge_status st = mat_t(full, &full_t);
  if (st != DATAMUNGE_OK) goto done;
  if ((st = mat_new(&coord, full.c, reduced.c)) != DATAMUNGE_OK) goto done;
  st = datamunge_stats_nested_coordinates(cv(full), cv(reduced), datamunge_text_of(k_method),
                                          mv(coord));
  if (st != DATAMUNGE_OK) goto done;

  if ((st = mat_new(&projected, n, q)) != DATAMUNGE_OK) goto done;
  long double scale = 0;
  for (size_t j = 0; j < q; ++j) {
    size_t reference = 0;
    for (size_t v = 1; v < visits; ++v)
      if (fabsl(contrasts.d[v * q + j]) > fabsl(contrasts.d[reference * q + j])) reference = v;
    for (size_t i = 0; i < n; ++i) {
      long double* cell = &projected.d[i * q + j];
      for (size_t v = 0; v < visits; ++v)
        if (contrasts.d[v * q + j] != 0)
          *cell += ((long double)AT(response, i, v) - AT(response, i, reference)) * contrasts.d[v * q + j];
      const long double a = fabsl(*cell);
      scale = scale < a ? a : scale;
    }
  }
  if (scale == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeated-measures ANOVA: zero residual contrast variation");
    goto done;
  }
  for (size_t k = 0; k < n * q; ++k) projected.d[k] /= scale;
  if ((st = mat_mul(full_t, projected, &tmp)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(full, tmp, &fitted)) != DATAMUNGE_OK) goto done;
  if ((st = mat_sub(projected, fitted, &residual)) != DATAMUNGE_OK) goto done;
  if ((st = mat_t(residual, &residual_t)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(residual_t, residual, &error)) != DATAMUNGE_OK) goto done;
  {
    const long double trace = squared_norm(residual);
    const long double epsilon_precision = 64 * LDBL_EPSILON * (n < visits ? visits : n);
    if (!(trace > epsilon_precision * epsilon_precision * squared_norm(projected))) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeated-measures ANOVA: zero residual contrast variation");
      goto done;
    }
    if ((st = mat_t(reduced, &reduced_t)) != DATAMUNGE_OK) goto done;
    if ((st = mat_mul(reduced_t, fitted, &tmp2)) != DATAMUNGE_OK) goto done;
    if ((st = mat_mul(reduced, tmp2, &back)) != DATAMUNGE_OK) goto done;
    if ((st = mat_sub(fitted, back, &hypothesis)) != DATAMUNGE_OK) goto done;
    const size_t residual_df = n - full.c;
    const size_t effect_df = full.c - reduced.c;
    const double f = (double)((squared_norm(hypothesis) / trace) * ((long double)residual_df / effect_df));
    const double df1 = (double)effect_df * q, df2 = (double)residual_df * q;
    const long double lower = 1.0L / q;
    const long double gg = clampl((trace * trace) / (q * squared_norm(error)), lower, 1.0L);
    datamunge_stats_RepeatedMeasuresANOVAResult result;
    result.f_statistic = f;
    result.has_huynh_feldt = 0;
    result.huynh_feldt.epsilon = result.huynh_feldt.df_numerator = 0;
    result.huynh_feldt.df_denominator = result.huynh_feldt.p_value = 0;
    if ((st = corrected(f, df1, df2, 1, &result.uncorrected)) != DATAMUNGE_OK) goto done;
    if ((st = corrected(f, df1, df2, gg, &result.greenhouse_geisser)) != DATAMUNGE_OK) goto done;
    if (q == 1) {
      result.huynh_feldt = result.uncorrected;
      result.has_huynh_feldt = 1;
    } else if (residual_df > 1) {
      const long double k_epsilon = gg * q;
      const long double denominator = q * (residual_df - k_epsilon);
      const long double hf = denominator > 0 ? ((residual_df + 1) * k_epsilon - 2) / denominator : 1;
      if ((st = corrected(f, df1, df2, clampl(hf, lower, 1.0L), &result.huynh_feldt)) != DATAMUNGE_OK) goto done;
      result.has_huynh_feldt = 1;
    }
    *out = result;
  }
done:
  mat_free(&full_t);
  mat_free(&coord);
  mat_free(&projected);
  mat_free(&tmp);
  mat_free(&fitted);
  mat_free(&residual);
  mat_free(&residual_t);
  mat_free(&error);
  mat_free(&reduced_t);
  mat_free(&tmp2);
  mat_free(&back);
  mat_free(&hypothesis);
  return st;
}

datamunge_status datamunge_stats_repeated_measures_anova(datamunge_cmat_f64 response,
                                                         datamunge_stats_RepeatedMeasuresANOVAResult* out) {
  const size_t n = response.rows, v = response.cols;
  if (n < 2 || v < 2 || !finite_matrix(response))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "repeated-measures ANOVA: requires two subjects, two visits and finite responses");
  DATAMUNGE_TRY(check_storage(v, v - 1));
  LdMat helmert = {0}, full = {0}, reduced = {0};
  datamunge_status st = mat_new(&helmert, v, v - 1);
  if (st != DATAMUNGE_OK) return st;
  for (size_t j = 0; j + 1 < v; ++j) {
    const long double k = (long double)(j + 1);
    const long double unit = 1 / sqrtl(k * (k + 1));
    for (size_t i = 0; i <= j; ++i) helmert.d[i * (v - 1) + j] = unit;
    helmert.d[(j + 1) * (v - 1) + j] = -k * unit;
  }
  if ((st = mat_new(&full, n, 1)) != DATAMUNGE_OK) goto done;
  {
    const long double value = 1 / sqrtl((long double)n);
    for (size_t i = 0; i < n; ++i) full.d[i] = value;
  }
  if ((st = mat_new(&reduced, n, 0)) != DATAMUNGE_OK) goto done;
  st = test_effect(response, full, reduced, helmert, out);
done:
  mat_free(&helmert);
  mat_free(&full);
  mat_free(&reduced);
  return st;
}

/** @brief Orthonormal design basis (empty for a design without columns). */
static datamunge_status design_basis(datamunge_cmat_f64 design, LdMat* out) {
  if (design.cols != 0 && design.rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / design.cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%s: dense design exceeds storage capacity", k_method);
  DATAMUNGE_TRY(mat_new(out, design.rows, design.cols));
  return datamunge_stats_orthonormal_design(design, datamunge_text_of(k_method), mv(*out));
}

datamunge_status datamunge_stats_repeated_measures_anova_designs(datamunge_cmat_f64 response,
                                                                 datamunge_cmat_f64 full_subject_design,
                                                                 datamunge_cmat_f64 reduced_subject_design,
                                                                 datamunge_cmat_f64 within_contrasts,
                                                                 datamunge_stats_RepeatedMeasuresANOVAResult* out) {
  const size_t n = response.rows, visits = response.cols;
  const size_t p = full_subject_design.cols, r = reduced_subject_design.cols;
  if (full_subject_design.rows != n || reduced_subject_design.rows != n || r >= p || p >= n ||
      within_contrasts.cols != visits || within_contrasts.rows == 0 || within_contrasts.rows >= visits ||
      !finite_matrix(response) || !finite_matrix(full_subject_design) || !finite_matrix(reduced_subject_design) ||
      !finite_matrix(within_contrasts))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "repeated-measures ANOVA: incompatible shapes or nonfinite data");
  LdMat contrasts = {0}, reduced = {0}, full = {0};
  /* Same evaluation order as the C++ original's call arguments (right to left). */
  datamunge_status st = contrast_basis(within_contrasts, &contrasts);
  if (st == DATAMUNGE_OK) st = design_basis(reduced_subject_design, &reduced);
  if (st == DATAMUNGE_OK) st = design_basis(full_subject_design, &full);
  if (st == DATAMUNGE_OK) st = test_effect(response, full, reduced, contrasts, out);
  mat_free(&contrasts);
  mat_free(&reduced);
  mat_free(&full);
  return st;
}
