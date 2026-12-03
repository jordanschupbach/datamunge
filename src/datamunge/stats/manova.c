/** @file manova.c
 *  @brief Multivariate analysis of variance through orthonormal model spaces and two singular
 *         value decompositions.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/manova.h>

#include "../base/u64map.h"
#include "linear_model_spaces.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/** @brief Row-major long double work matrix. */
typedef struct LdMat {
  long double* d;
  size_t r, c;
} LdMat;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "MANOVA: out of memory"); }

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

static datamunge_status mat_mul(LdMat a, LdMat b, LdMat* out) {
  if (a.c != b.r) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*: cols != rhs.rows");
  DATAMUNGE_TRY(mat_new(out, a.r, b.c));
  return datamunge_linalg_dense_matmul_ld(cv(a), cv(b), mv(*out));
}

static datamunge_status mat_t(LdMat a, LdMat* out) {
  DATAMUNGE_TRY(mat_new(out, a.c, a.r));
  return datamunge_linalg_dense_transpose_ld(cv(a), mv(*out));
}

static datamunge_status mat_sub(LdMat a, LdMat b, LdMat* out) {
  DATAMUNGE_TRY(mat_new(out, a.r, a.c));
  return datamunge_linalg_dense_sub_ld(cv(a), cv(b), mv(*out));
}

static int finite_matrix(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

/** @brief Converts the response to long double, scaled per outcome (optionally shifted by its
 *         first row); @p scales receives the multipliers. */
static datamunge_status scale_response(datamunge_cmat_f64 response, int remove_baseline, LdMat* values,
                                       long double** scales) {
  const size_t n = response.rows, p = response.cols;
  if (n > ((size_t)PTRDIFF_MAX / sizeof(long double)) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MANOVA: response workspace exceeds storage capacity");
  DATAMUNGE_TRY(mat_new(values, n, p));
  *scales = (long double*)datamunge_calloc(p, sizeof(long double));
  if (!*scales) return no_memory();
  long double* s = *scales;
  for (size_t j = 0; j < p; ++j) {
    const long double reference = remove_baseline ? (long double)AT(response, 0, j) : 0;
    for (size_t i = 0; i < n; ++i) {
      values->d[i * p + j] = AT(response, i, j) - reference;
      const long double a = fabsl(values->d[i * p + j]);
      s[j] = s[j] < a ? a : s[j];
    }
    if (s[j] == 0) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MANOVA: zero residual outcome variance");
    for (size_t i = 0; i < n; ++i) values->d[i * p + j] /= s[j];
  }
  return DATAMUNGE_OK;
}

/** @brief Whether the reduced basis spans the constant vector. */
static datamunge_status includes_intercept(LdMat reduced, int* out) {
  *out = 0;
  if (reduced.c == 0) return DATAMUNGE_OK;
  LdMat rt = {0};
  long double *ones = NULL, *coef = NULL, *projection = NULL;
  datamunge_status st = mat_t(reduced, &rt);
  if (st != DATAMUNGE_OK) goto done;
  ones = (long double*)datamunge_alloc(reduced.r * sizeof(long double) + 1);
  coef = (long double*)datamunge_alloc(reduced.c * sizeof(long double) + 1);
  projection = (long double*)datamunge_alloc(reduced.r * sizeof(long double) + 1);
  if (!ones || !coef || !projection) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < reduced.r; ++i) ones[i] = 1;
  st = datamunge_linalg_dense_matvec_ld(cv(rt), datamunge_cvec_ld_of(ones, reduced.r), datamunge_vec_ld_of(coef, reduced.c));
  if (st != DATAMUNGE_OK) goto done;
  st = datamunge_linalg_dense_matvec_ld(cv(reduced), datamunge_cvec_ld_of(coef, reduced.c),
                                        datamunge_vec_ld_of(projection, reduced.r));
  if (st != DATAMUNGE_OK) goto done;
  {
    const long double tolerance = 64 * LDBL_EPSILON * sqrtl((long double)reduced.r);
    int all = 1;
    for (size_t i = 0; i < reduced.r && all; ++i)
      if (!(fabsl(1 - projection[i]) <= tolerance)) all = 0;
    *out = all;
  }
done:
  mat_free(&rt);
  datamunge_free(ones);
  datamunge_free(coef);
  datamunge_free(projection);
  return st;
}

/** @brief Symmetric cross-product of @p values in the original response units (p x p row-major). */
static datamunge_status cross_product(LdMat values, const long double* scales, double* result) {
  const size_t p = values.c;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k) {
      long double entry = 0;
      for (size_t r = 0; r < values.r; ++r) entry += values.d[r * p + j] * values.d[r * p + k];
      entry *= scales[j] * scales[k];
      if (!isfinite(entry) || fabsl(entry) > DBL_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "MANOVA: cross-product exceeds the finite reporting range");
      result[j * p + k] = result[k * p + j] = (double)entry;
    }
  return DATAMUNGE_OK;
}

/** @brief Narrows a nonnegative value, mapping values above DBL_MAX to infinity. */
static double statistic(long double value) { return value > DBL_MAX ? (double)INFINITY : (double)value; }

/** @brief A criterion and its F reference where both degrees of freedom are positive. */
static datamunge_status reference(long double criterion, long double f, long double df1, long double df2,
                                  datamunge_stats_MANOVACriterion* out) {
  datamunge_stats_MANOVACriterion result;
  memset(&result, 0, sizeof result);
  result.statistic = statistic(criterion);
  if (df1 > 0 && df2 > 0) {
    const double value = statistic(f), numerator = (double)df1, denominator = (double)df2;
    double p = 0;
    DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(value, numerator, denominator, &p));
    result.has_reference = 1;
    result.reference.statistic = value;
    result.reference.df_numerator = numerator;
    result.reference.df_denominator = denominator;
    result.reference.p_value = p;
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief The four criteria with the usual F transformations. */
static datamunge_status fill_criteria(datamunge_stats_MANOVAResult* result, const long double* roots, size_t nroots,
                                      size_t p) {
  const long double s = (long double)nroots;
  const long double dimension = (long double)p, effect = (long double)result->hypothesis_df;
  const long double error = (long double)result->error_df;
  const long double larger = dimension < effect ? effect : dimension;
  long double trace = 0, log_wilks = 0, pillai = 0, pillai_complement = 0;
  for (size_t k = 0; k < nroots; ++k) {
    const long double value = roots[k];
    const long double denominator = 1 + value;
    trace += value;
    log_wilks -= log1pl(value);
    pillai += value / denominator;
    pillai_complement += 1 / denominator;
  }
  const long double df1 = s * larger, pillai_df2 = s * (error - dimension + s);
  DATAMUNGE_TRY(reference(pillai, (pillai_df2 / df1) * (pillai / pillai_complement), df1, pillai_df2, &result->pillai));

  const long double pd = dimension * effect, denominator = dimension * dimension + effect * effect - 5;
  const long double rao = denominator > 0 ? sqrtl((pd * pd - 4) / denominator) : 1.0L;
  const long double wilks_df2 = (error - (dimension - effect + 1) / 2) * rao - (pd - 2) / 2;
  DATAMUNGE_TRY(reference(expl(log_wilks), expm1l(-log_wilks / rao) * wilks_df2 / pd, pd, wilks_df2, &result->wilks));

  const long double hl_df2 = 2 + s * (error - dimension - 1);
  DATAMUNGE_TRY(reference(trace, (hl_df2 * trace) / (s * df1), df1, hl_df2, &result->hotelling_lawley));

  const long double roy_df2 = error - larger + effect;
  return reference(roots[0], roy_df2 * roots[0] / larger, larger, roy_df2, &result->roy);
}

/** @brief Cross-products and covariance-ratio roots from two singular value decompositions.
 *         Takes ownership of nothing; modifies @p error, @p hypothesis and @p scales in place. */
static datamunge_status finalize(LdMat error, LdMat hypothesis, long double* scales, size_t effect_df,
                                 size_t error_df, datamunge_stats_MANOVAResult* out) {
  const size_t n = error.r, p = error.c;
  const long double negligible = 16 * LDBL_EPSILON * sqrtl((long double)n);
  for (size_t j = 0; j < p; ++j) {
    long double scale = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double a = fabsl(error.d[i * p + j]);
      scale = scale < a ? a : scale;
    }
    if (scale <= negligible)
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MANOVA: full model leaves no residual variation in an outcome");
    for (size_t i = 0; i < n; ++i) error.d[i * p + j] /= scale;
    for (size_t i = 0; i < hypothesis.r; ++i) hypothesis.d[i * p + j] /= scale;
    scales[j] *= scale;
  }
  LdMat U = {0}, V = {0}, weighted = {0}, U2 = {0}, V2 = {0};
  long double *s = NULL, *s2 = NULL, *roots = NULL;
  datamunge_stats_MANOVAResult result;
  memset(&result, 0, sizeof result);
  datamunge_status st;
  const size_t k = n < p ? n : p;
  if ((st = mat_new(&U, n, k)) != DATAMUNGE_OK || (st = mat_new(&V, p, k)) != DATAMUNGE_OK) goto done;
  s = (long double*)datamunge_calloc(k + 1, sizeof(long double));
  if (!s) {
    st = no_memory();
    goto done;
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  if ((st = datamunge_linalg_svd_ld(cv(error), 0.0L, 60, mv(U), s, mv(V), &info)) != DATAMUNGE_OK) goto done;
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "MANOVA: residual factorization failed");
    goto done;
  }
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, n, p, (long double)(n * DBL_EPSILON)) != p) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MANOVA: singular full-model residual covariance");
    goto done;
  }
  if ((st = mat_mul(hypothesis, V, &weighted)) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j)
    for (size_t i = 0; i < weighted.r; ++i) weighted.d[i * weighted.c + j] /= s[j];
  {
    const size_t h = weighted.r, k2 = h < p ? h : p;
    if ((st = mat_new(&U2, h, k2)) != DATAMUNGE_OK || (st = mat_new(&V2, p, k2)) != DATAMUNGE_OK) goto done;
    s2 = (long double*)datamunge_calloc(k2 + 1, sizeof(long double));
    if (!s2) {
      st = no_memory();
      goto done;
    }
    datamunge_linalg_SVDInfo info2 = {0, 0, 0};
    if ((st = datamunge_linalg_svd_ld(cv(weighted), 0.0L, 60, mv(U2), s2, mv(V2), &info2)) != DATAMUNGE_OK) goto done;
    if (!info2.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "MANOVA: hypothesis factorization failed");
      goto done;
    }
  }
  result.dimension = p;
  result.hypothesis = (double*)datamunge_calloc(p * p + 1, sizeof(double));
  result.error = (double*)datamunge_calloc(p * p + 1, sizeof(double));
  if (!result.hypothesis || !result.error) {
    st = no_memory();
    goto done;
  }
  if ((st = cross_product(hypothesis, scales, result.hypothesis)) != DATAMUNGE_OK) goto done;
  if ((st = cross_product(error, scales, result.error)) != DATAMUNGE_OK) goto done;
  result.hypothesis_df = effect_df;
  result.error_df = error_df;
  {
    const size_t nroots = p < effect_df ? p : effect_df;
    roots = (long double*)datamunge_calloc(nroots + 1, sizeof(long double));
    result.roots = (double*)datamunge_calloc(nroots + 1, sizeof(double));
    if (!roots || !result.roots) {
      st = no_memory();
      goto done;
    }
    result.roots_size = nroots;
    for (size_t r = 0; r < nroots; ++r) {
      roots[r] = s2[r] * s2[r];
      result.roots[r] = statistic(roots[r]);
    }
    if ((st = fill_criteria(&result, roots, nroots, p)) != DATAMUNGE_OK) goto done;
  }
  *out = result;
  memset(&result, 0, sizeof result);
done:
  datamunge_stats_MANOVAResult_clear(&result);
  mat_free(&U);
  mat_free(&V);
  mat_free(&weighted);
  mat_free(&U2);
  mat_free(&V2);
  datamunge_free(s);
  datamunge_free(s2);
  datamunge_free(roots);
  return st;
}

void datamunge_stats_MANOVAResult_clear(datamunge_stats_MANOVAResult* result) {
  if (!result) return;
  datamunge_free(result->hypothesis);
  datamunge_free(result->error);
  datamunge_free(result->roots);
  memset(result, 0, sizeof *result);
}

/** @brief Orthonormal design basis (empty for a design without columns). */
static datamunge_status design_basis(datamunge_cmat_f64 design, LdMat* out) {
  if (design.cols != 0 && design.rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / design.cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MANOVA: dense design exceeds storage capacity");
  DATAMUNGE_TRY(mat_new(out, design.rows, design.cols));
  return datamunge_stats_orthonormal_design(design, datamunge_text_of("MANOVA"), mv(*out));
}

datamunge_status datamunge_stats_manova(datamunge_cmat_f64 response, datamunge_cmat_f64 full_design,
                                        datamunge_cmat_f64 reduced_design, datamunge_stats_MANOVAResult* out) {
  const size_t n = response.rows, p = response.cols, full_rank = full_design.cols, reduced_rank = reduced_design.cols;
  if (p == 0 || full_design.rows != n || reduced_design.rows != n || full_rank >= n || reduced_rank >= full_rank ||
      n - full_rank < p || !finite_matrix(response) || !finite_matrix(full_design) || !finite_matrix(reduced_design))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "MANOVA: incompatible models, nonfinite input or insufficient residual degrees of freedom");
  LdMat full = {0}, reduced = {0}, nested = {0}, values = {0}, full_t = {0}, fitted_full = {0}, back = {0},
        error = {0}, nested_t = {0}, coord = {0}, back2 = {0}, hypothesis = {0};
  long double* scales = NULL;
  int intercept = 0;
  datamunge_status st;
  if ((st = design_basis(full_design, &full)) != DATAMUNGE_OK) goto done;
  if ((st = design_basis(reduced_design, &reduced)) != DATAMUNGE_OK) goto done;
  if ((st = mat_new(&nested, full.c, reduced.c)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_stats_nested_coordinates(cv(full), cv(reduced), datamunge_text_of("MANOVA"), mv(nested))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = includes_intercept(reduced, &intercept)) != DATAMUNGE_OK) goto done;
  if ((st = scale_response(response, intercept, &values, &scales)) != DATAMUNGE_OK) goto done;
  if ((st = mat_t(full, &full_t)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(full_t, values, &fitted_full)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(full, fitted_full, &back)) != DATAMUNGE_OK) goto done;
  if ((st = mat_sub(values, back, &error)) != DATAMUNGE_OK) goto done;
  if ((st = mat_t(nested, &nested_t)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(nested_t, fitted_full, &coord)) != DATAMUNGE_OK) goto done;
  if ((st = mat_mul(nested, coord, &back2)) != DATAMUNGE_OK) goto done;
  if ((st = mat_sub(fitted_full, back2, &hypothesis)) != DATAMUNGE_OK) goto done;
  st = finalize(error, hypothesis, scales, full_rank - reduced_rank, n - full_rank, out);
done:
  mat_free(&full);
  mat_free(&reduced);
  mat_free(&nested);
  mat_free(&values);
  mat_free(&full_t);
  mat_free(&fitted_full);
  mat_free(&back);
  mat_free(&error);
  mat_free(&nested_t);
  mat_free(&coord);
  mat_free(&back2);
  mat_free(&hypothesis);
  datamunge_free(scales);
  return st;
}

datamunge_status datamunge_stats_one_way_manova(datamunge_cmat_f64 response, const int64_t* group, size_t n_group,
                                                datamunge_stats_MANOVAResult* out) {
  const size_t n = response.rows, p = response.cols;
  if (p == 0 || n != n_group || !finite_matrix(response))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MANOVA: incompatible groups or nonfinite response");
  datamunge_u64map index;
  datamunge_u64map_init(&index);
  size_t *counts = NULL, *positions = NULL, levels = 0;
  LdMat values = {0}, means = {0};
  long double *scales = NULL, *grand_mean = NULL;
  datamunge_status st = DATAMUNGE_OK;
  counts = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  positions = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  if (!counts || !positions) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    size_t row = 0;
    int created = 0;
    if ((st = datamunge_u64map_emplace(&index, (uint64_t)group[i], levels, &row, &created)) != DATAMUNGE_OK) goto done;
    if (created) ++levels;
    positions[i] = row;
    ++counts[row];
  }
  if (levels < 2 || n - levels < p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MANOVA: insufficient groups or residual degrees of freedom");
    goto done;
  }
  if ((st = scale_response(response, 1, &values, &scales)) != DATAMUNGE_OK) goto done;
  if ((st = mat_new(&means, levels, p)) != DATAMUNGE_OK) goto done;
  grand_mean = (long double*)datamunge_calloc(p, sizeof(long double));
  if (!grand_mean) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      means.d[positions[i] * p + j] += values.d[i * p + j];
      grand_mean[j] += values.d[i * p + j];
    }
  for (size_t j = 0; j < p; ++j) grand_mean[j] /= n;
  for (size_t k = 0; k < levels; ++k)
    for (size_t j = 0; j < p; ++j) means.d[k * p + j] /= counts[k];
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) values.d[i * p + j] -= means.d[positions[i] * p + j];
  for (size_t k = 0; k < levels; ++k) {
    const long double size = sqrtl((long double)counts[k]);
    for (size_t j = 0; j < p; ++j) means.d[k * p + j] = size * (means.d[k * p + j] - grand_mean[j]);
  }
  st = finalize(values, means, scales, levels - 1, n - levels, out);
done:
  datamunge_u64map_free(&index);
  datamunge_free(counts);
  datamunge_free(positions);
  mat_free(&values);
  mat_free(&means);
  datamunge_free(scales);
  datamunge_free(grand_mean);
  return st;
}
