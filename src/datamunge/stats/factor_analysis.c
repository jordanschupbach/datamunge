/** @file factor_analysis.c
 *  @brief Principal-axis extraction, orthogonal and oblique rotation, and covariance checks
 *         behind datamunge/stats/factor_analysis.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/factor_analysis.h>
#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "FactorAnalysis: out of memory");
}

/** @brief Converts extended arithmetic to a finite double, allowing underflow. */
static datamunge_status finite_fa(long double x, double* out) {
  const double y = (double)x;
  if (out) *out = y;
  if (!isfinite(y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: nonfinite/unrepresentable arithmetic");
  return DATAMUNGE_OK;
}

/** @brief Sets @p st from @p expr and jumps to `done` on failure. */
#define CK(expr)                                  \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

/** @brief Entry (i, j) of a read-only view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}
/** @brief Entry (i, j) of a writable view. */
static double* at_mut(datamunge_mat_f64 m, size_t i, size_t j) {
  return &m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}
/** @brief Row-major read-only view. */
static datamunge_cmat_f64 cm(const double* d, size_t r, size_t c) { return datamunge_cmat_f64_of(d, r, c); }
/** @brief Row-major read-only long double view. */
static datamunge_cmat_ld lc(const long double* d, size_t r, size_t c) { return datamunge_cmat_ld_of(d, r, c); }
/** @brief Row-major writable long double view. */
static datamunge_mat_ld lm(long double* d, size_t r, size_t c) { return datamunge_mat_ld_of(d, r, c); }
/** @brief @p n long doubles (at least one). */
static long double* ld_alloc(size_t n) { return datamunge_alloc((n ? n : 1) * sizeof(long double)); }
/** @brief @p n doubles (at least one). */
static double* d_alloc(size_t n) { return datamunge_alloc((n ? n : 1) * sizeof(double)); }

/** @brief Descending eigenpairs of a symmetric p x p matrix normalized by its largest magnitude
 *         first (A is overwritten). */
static datamunge_status scaled_eigen(double* A, size_t p, double* values, double* vectors) {
  double scale = 0;
  for (size_t i = 0; i < p * p; ++i) scale = scale < fabs(A[i]) ? fabs(A[i]) : scale;
  if (scale > 0)
    for (size_t i = 0; i < p * p; ++i) A[i] /= scale;
  DATAMUNGE_TRY(datamunge_linalg_jacobi_eigen_f64(cm(A, p, p), 1e-12, 100, values, datamunge_mat_f64_of(vectors, p, p)));
  for (size_t i = 0; i < p; ++i) DATAMUNGE_TRY(finite_fa((long double)values[i] * scale, &values[i]));
  return DATAMUNGE_OK;
}

/** @brief V diag(1 / max(lambda, 1e-8 max diag A)) V^T of a symmetric p x p matrix. */
static datamunge_status symmetric_inverse(const double* A, size_t p, double* inv) {
  double* work = d_alloc(p * p);
  double* values = d_alloc(p);
  double* vectors = d_alloc(p * p);
  datamunge_status st = DATAMUNGE_OK;
  if (!work || !values || !vectors) {
    st = no_memory();
    goto done;
  }
  memcpy(work, A, p * p * sizeof *work);
  CK(scaled_eigen(work, p, values, vectors));
  double scale = 0;
  for (size_t i = 0; i < p; ++i) scale = scale < A[i * p + i] ? A[i * p + i] : scale;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) {
      long double sum = 0;
      for (size_t c = 0; c < p; ++c) {
        const long double floor = 1e-8L * scale, v = values[c];
        const long double lambda = v < floor ? floor : v;
        sum += (long double)vectors[i * p + c] * vectors[j * p + c] / lambda;
      }
      CK(finite_fa(sum, &inv[i * p + j]));
    }
done:
  datamunge_free(work);
  datamunge_free(values);
  datamunge_free(vectors);
  return st;
}

size_t datamunge_stats_factor_analysis_heywood_count(datamunge_cmat_f64 C, datamunge_cmat_f64 L) {
  size_t count = 0;
  for (size_t j = 0; j < L.rows; ++j) {
    long double h = 0;
    for (size_t c = 0; c < L.cols; ++c) h += (long double)at(L, j, c) * at(L, j, c);
    const long double v = at(C, j, j);
    if (h - at(C, j, j) > 64 * DBL_EPSILON * (h < v ? v : h)) ++count;
  }
  return count;
}

/** @brief Kaiser-normalized pairwise varimax of p x k @p L in place, accumulating the column
 *         transform into k x k @p axes when not NULL. */
static datamunge_status varimax(double* L, size_t p, size_t k, size_t max_iter, double tol, long double* axes,
                                bool* converged_out) {
  *converged_out = true;
  if (k < 2) return DATAMUNGE_OK;
  double* norm = d_alloc(p);
  if (!norm) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < p; ++j) {
    long double ss = 0.0;
    for (size_t c = 0; c < k; ++c) ss += (long double)L[j * k + c] * L[j * k + c];
    CK(finite_fa(sqrtl(ss), &norm[j]));
    if (norm[j] > 0.0)
      for (size_t c = 0; c < k; ++c) L[j * k + c] /= norm[j];
  }
  double prev_crit = 0.0;
  bool converged = false;
  for (size_t iter = 0; iter < max_iter; ++iter) {
    for (size_t a = 0; a < k; ++a)
      for (size_t b = a + 1; b < k; ++b) {
        double sum_u = 0.0, sum_v = 0.0, sum_u2mv2 = 0.0, sum_2uv = 0.0;
        for (size_t j = 0; j < p; ++j) {
          const double x = L[j * k + a], y = L[j * k + b];
          const double u = x * x - y * y;
          const double v = 2.0 * x * y;
          sum_u += u;
          sum_v += v;
          sum_u2mv2 += u * u - v * v;
          sum_2uv += 2.0 * u * v;
        }
        const double num = sum_2uv - 2.0 * sum_u * sum_v / (double)p;
        const double den = sum_u2mv2 - (sum_u * sum_u - sum_v * sum_v) / (double)p;
        const double theta = 0.25 * atan2(num, den);
        if (fabs(theta) < 1e-12) continue;
        const double c = cos(theta), s = sin(theta);
        for (size_t j = 0; j < p; ++j) {
          const double x = L[j * k + a], y = L[j * k + b];
          L[j * k + a] = c * x + s * y;
          L[j * k + b] = -s * x + c * y;
        }
        if (axes)
          for (size_t j = 0; j < k; ++j) {
            const long double x = axes[j * k + a], y = axes[j * k + b];
            axes[j * k + a] = c * x + s * y;
            axes[j * k + b] = -s * x + c * y;
          }
      }
    double crit = 0.0;
    for (size_t c = 0; c < k; ++c) {
      double s1 = 0.0, s2 = 0.0;
      for (size_t j = 0; j < p; ++j) {
        const double q = L[j * k + c] * L[j * k + c];
        s1 += q;
        s2 += q * q;
      }
      crit += s2 - s1 * s1 / (double)p;
    }
    if (iter > 0 && fabs(crit - prev_crit) < tol) {
      converged = true;
      break;
    }
    prev_crit = crit;
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t c = 0; c < k; ++c) CK(finite_fa((long double)L[j * k + c] * norm[j], &L[j * k + c]));
  *converged_out = converged;
done:
  datamunge_free(norm);
  return st;
}

datamunge_status datamunge_stats_varimax_rotation(datamunge_cmat_f64 loadings, size_t max_iter, double tolerance,
                                                  datamunge_mat_f64 out) {
  const size_t p = loadings.rows, k = loadings.cols;
  if (p == 0 || k == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "varimax_rotation: loadings must be nonempty");
  if (max_iter == 0 || !(tolerance > 0) || !isfinite(tolerance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "varimax_rotation: max_iter and tolerance must be positive");
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < k; ++j)
      if (!isfinite(at(loadings, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "varimax_rotation: loadings must be finite");
  double* L = d_alloc(p * k);
  if (!L) return no_memory();
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < k; ++j) L[i * k + j] = at(loadings, i, j);
  bool converged;
  const datamunge_status st = varimax(L, p, k, max_iter, tolerance, NULL, &converged);
  if (st == DATAMUNGE_OK)
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j < k; ++j) *at_mut(out, i, j) = L[i * k + j];
  datamunge_free(L);
  return st;
}

/** @brief Validates rotation controls and scales loadings to unit maximum magnitude. */
static datamunge_status rotation_input(datamunge_cmat_f64 input, size_t max_iter, double tolerance,
                                       long double* scaled, double* scale_out) {
  if (input.cols == 0 || input.rows < input.cols || max_iter == 0 || !(tolerance > 0) || !isfinite(tolerance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "oblique rotation: invalid dimensions or controls");
  double scale = 0;
  for (size_t i = 0; i < input.rows; ++i)
    for (size_t j = 0; j < input.cols; ++j) {
      const double value = at(input, i, j);
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "oblique rotation: loadings must be finite");
      scale = scale < fabs(value) ? fabs(value) : scale;
    }
  if (scale == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "oblique rotation: loadings must have full column rank");
  for (size_t i = 0; i < input.rows; ++i)
    for (size_t j = 0; j < input.cols; ++j) scaled[i * input.cols + j] = (long double)at(input, i, j) / scale;
  *scale_out = scale;
  return DATAMUNGE_OK;
}

/** @brief Thin SVD of p x k @p loadings (U p x k, s k, V k x k) checked for full column rank. */
static datamunge_status rotation_svd(const long double* loadings, size_t p, size_t k, long double* U, long double* s,
                                     long double* V) {
  datamunge_linalg_SVDInfo info;
  memset(&info, 0, sizeof info);
  DATAMUNGE_TRY(datamunge_linalg_svd_ld(lc(loadings, p, k), 0.0L, 60, lm(U, p, k), s, lm(V, k, k), &info));
  if (!info.converged)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "oblique rotation: loading rank factorization failed");
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, p, k, (long double)((double)p * DBL_EPSILON)) != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "oblique rotation: loadings must have full column rank");
  return DATAMUNGE_OK;
}

/** @brief Scales every column of the r x c @p axes to unit length. */
static void normalize_axes(long double* axes, size_t r, size_t c) {
  for (size_t j = 0; j < c; ++j) {
    long double length = 0;
    for (size_t i = 0; i < r; ++i) length = hypotl(length, axes[i * c + j]);
    for (size_t i = 0; i < r; ++i) axes[i * c + j] /= length;
  }
}

/** @brief Inverse transpose of a k x k rotation, or *ok = 0 when it is numerically singular. */
static datamunge_status inverse_transpose(const long double* rotation, size_t k, long double* inverse, int* ok) {
  *ok = 0;
  long double* lu = ld_alloc(k * k);
  size_t* piv = datamunge_alloc(k * sizeof *piv);
  datamunge_status st = DATAMUNGE_OK;
  if (!lu || !piv) {
    st = no_memory();
    goto done;
  }
  CK(datamunge_linalg_dense_transpose_ld(lc(rotation, k, k), lm(lu, k, k)));
  int singular = 0;
  CK(datamunge_linalg_lu_ld(lm(lu, k, k), piv, &singular));
  if (singular) goto done;
  CK(datamunge_linalg_LUDecomposition_inverse_ld(lc(lu, k, k), piv, singular, lm(inverse, k, k)));
  long double matrix_norm = 0, inverse_norm = 0;
  for (size_t i = 0; i < k * k; ++i) {
    const long double a = fabsl(rotation[i]);
    matrix_norm = matrix_norm < a ? a : matrix_norm;
    const long double value = fabsl(inverse[i]);
    if (!isfinite(value)) goto done;
    inverse_norm = inverse_norm < value ? value : inverse_norm;
  }
  if (matrix_norm * inverse_norm * k > 1 / sqrt(DBL_EPSILON)) goto done;
  *ok = 1;
done:
  datamunge_free(lu);
  datamunge_free(piv);
  return st;
}

/** @brief Pattern, structure and unit-diagonal factor correlation in original units. */
static datamunge_status rotation_result(const long double* pattern, const long double* axes, size_t p, size_t k,
                                        double scale, double* out_pattern, double* out_structure, double* out_phi) {
  long double* t = ld_alloc(k * k);
  long double* phi = ld_alloc(k * k);
  long double* structure = ld_alloc(p * k);
  datamunge_status st = DATAMUNGE_OK;
  if (!t || !phi || !structure) {
    st = no_memory();
    goto done;
  }
  CK(datamunge_linalg_dense_transpose_ld(lc(axes, k, k), lm(t, k, k)));
  CK(datamunge_linalg_dense_matmul_ld(lc(t, k, k), lc(axes, k, k), lm(phi, k, k)));
  CK(datamunge_linalg_dense_matmul_ld(lc(pattern, p, k), lc(phi, k, k), lm(structure, p, k)));
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) out_phi[i * k + j] = i == j ? 1.0 : 0.0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < i; ++j) {
      CK(finite_fa(phi[i * k + j], &out_phi[i * k + j]));
      out_phi[j * k + i] = out_phi[i * k + j];
    }
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < k; ++j) {
      CK(finite_fa(pattern[i * k + j] * scale, &out_pattern[i * k + j]));
      CK(finite_fa(structure[i * k + j] * scale, &out_structure[i * k + j]));
    }
done:
  datamunge_free(t);
  datamunge_free(phi);
  datamunge_free(structure);
  return st;
}

/** @brief Direct oblimin criterion of p x k @p pattern and its derivative @p gradient. */
static long double oblimin_criterion(const long double* pattern, size_t p, size_t k, long double gamma,
                                     long double* row_squares, long double* col_squares, long double* gradient) {
  for (size_t i = 0; i < p; ++i) row_squares[i] = 0;
  for (size_t j = 0; j < k; ++j) col_squares[j] = 0;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < k; ++j) {
      const long double square = pattern[i * k + j] * pattern[i * k + j];
      row_squares[i] += square;
      col_squares[j] += square;
    }
  long double total = 0.0L;
  for (size_t j = 0; j < k; ++j) total = total + col_squares[j];
  long double value = 0;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < k; ++j) {
      const long double loading = pattern[i * k + j];
      const long double weight = row_squares[i] - loading * loading - gamma * (total - col_squares[j]) / p;
      gradient[i * k + j] = loading * weight;
      value += loading * gradient[i * k + j];
    }
  return value / 4;
}

/** @brief Axis gradient projected onto the unit-column tangent planes; returns its squared norm. */
static datamunge_status projected_gradient(const long double* axes, const long double* inverse,
                                           const long double* pattern, const long double* derivative, size_t p,
                                           size_t k, long double* t1, long double* t2, long double* t3,
                                           long double* gradient, long double* squared_norm) {
  DATAMUNGE_TRY(datamunge_linalg_dense_transpose_ld(lc(derivative, p, k), lm(t1, k, p)));
  DATAMUNGE_TRY(datamunge_linalg_dense_matmul_ld(lc(t1, k, p), lc(pattern, p, k), lm(t2, k, k)));
  DATAMUNGE_TRY(datamunge_linalg_dense_matmul_ld(lc(inverse, k, k), lc(t2, k, k), lm(t3, k, k)));
  DATAMUNGE_TRY(datamunge_linalg_dense_scale_ld(lc(t3, k, k), -1.0L, lm(gradient, k, k)));
  long double sq = 0;
  for (size_t j = 0; j < k; ++j) {
    long double radial = 0;
    for (size_t i = 0; i < k; ++i) radial += axes[i * k + j] * gradient[i * k + j];
    for (size_t i = 0; i < k; ++i) {
      long double* component = &gradient[i * k + j];
      *component -= radial * axes[i * k + j];
      sq += *component * *component;
    }
  }
  *squared_norm = sq;
  return DATAMUNGE_OK;
}

/** @brief Single-factor rotations return the loadings unchanged. */
static void trivial_rotation(datamunge_cmat_f64 loadings, double* pattern, double* structure, double* phi,
                             bool* converged) {
  for (size_t i = 0; i < loadings.rows; ++i) pattern[i] = structure[i] = at(loadings, i, 0);
  phi[0] = 1.0;
  *converged = true;
}

/** @brief Set identity on a k x k long double matrix. */
static void identity_ld(long double* m, size_t k) {
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) m[i * k + j] = i == j ? 1.0L : 0.0L;
}

datamunge_status datamunge_stats_oblimin(datamunge_cmat_f64 loadings, double gamma_in, size_t max_iter,
                                         double tolerance, double* out_pattern, double* out_structure,
                                         double* out_phi, bool* converged) {
  if (!isfinite(gamma_in)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "oblimin: gamma must be finite");
  const size_t p = loadings.rows, k = loadings.cols;
  const long double gamma = gamma_in;
  long double* scaled = ld_alloc(p * k);
  if (!scaled) return no_memory();
  double scale = 0;
  datamunge_status st = rotation_input(loadings, max_iter, tolerance, scaled, &scale);
  if (st != DATAMUNGE_OK || k == 1) {
    if (st == DATAMUNGE_OK) trivial_rotation(loadings, out_pattern, out_structure, out_phi, converged);
    datamunge_free(scaled);
    return st;
  }
  /* Workspace: k x k matrices and p x k matrices. */
  enum { KK = 13, PK = 7 };
  long double* kk = ld_alloc(KK * k * k);
  long double* pk = ld_alloc(PK * p * k);
  long double* rows = ld_alloc(p + k + k);
  double* orthogonal = d_alloc(p * k);
  if (!kk || !pk || !rows || !orthogonal) {
    st = no_memory();
    goto done;
  }
  long double *axes = kk, *inverse = kk + k * k, *alt_axes = kk + 2 * k * k, *alt_inverse = kk + 3 * k * k,
              *t2 = kk + 4 * k * k, *t3 = kk + 5 * k * k, *gradient = kk + 6 * k * k, *candidate = kk + 7 * k * k,
              *cand_inverse = kk + 8 * k * k, *cand_gradient = kk + 9 * k * k, *sv = kk + 10 * k * k,
              *U_dummy_v = kk + 11 * k * k, *t4 = kk + 12 * k * k;
  long double *pattern = pk, *derivative = pk + p * k, *alt_pattern = pk + 2 * p * k, *alt_derivative = pk + 3 * p * k,
              *cand_pattern = pk + 4 * p * k, *cand_derivative = pk + 5 * p * k, *t1 = pk + 6 * p * k;
  long double *row_sq = rows, *col_sq = rows + p;
  {
    long double* U = ld_alloc(p * k);
    if (!U) {
      st = no_memory();
      goto done;
    }
    st = rotation_svd(scaled, p, k, U, sv, U_dummy_v);
    datamunge_free(U);
    if (st != DATAMUNGE_OK) goto done;
  }
  identity_ld(axes, k);
  identity_ld(inverse, k);
  memcpy(pattern, scaled, p * k * sizeof *pattern);
  long double value = oblimin_criterion(pattern, p, k, gamma, row_sq, col_sq, derivative);
  for (size_t i = 0; i < p * k; ++i) orthogonal[i] = (double)scaled[i];
  identity_ld(alt_axes, k);
  bool ignored;
  CK(varimax(orthogonal, p, k, max_iter, tolerance, alt_axes, &ignored));
  normalize_axes(alt_axes, k, k);
  int ok = 0;
  CK(inverse_transpose(alt_axes, k, alt_inverse, &ok));
  if (ok) {
    CK(datamunge_linalg_dense_matmul_ld(lc(scaled, p, k), lc(alt_inverse, k, k), lm(alt_pattern, p, k)));
    const long double alternative = oblimin_criterion(alt_pattern, p, k, gamma, row_sq, col_sq, alt_derivative);
    if (alternative < value) {
      memcpy(axes, alt_axes, k * k * sizeof *axes);
      memcpy(inverse, alt_inverse, k * k * sizeof *inverse);
      memcpy(pattern, alt_pattern, p * k * sizeof *pattern);
      value = alternative;
      memcpy(derivative, alt_derivative, p * k * sizeof *derivative);
    }
  }
  long double step = 1;
  for (size_t iteration = 0;; ++iteration) {
    long double squared_norm;
    CK(projected_gradient(axes, inverse, pattern, derivative, p, k, t1, t2, t3, gradient, &squared_norm));
    if (sqrtl(squared_norm) <= tolerance) {
      st = rotation_result(pattern, axes, p, k, scale, out_pattern, out_structure, out_phi);
      *converged = true;
      goto done;
    }
    if (iteration == max_iter || !isfinite(squared_norm)) break;
    step = 16.0L < 2 * step ? 16.0L : 2 * step;
    bool accepted = false;
    for (int trial = 0; trial < 50; ++trial, step *= .5L) {
      CK(datamunge_linalg_dense_scale_ld(lc(gradient, k, k), step, lm(t3, k, k)));
      CK(datamunge_linalg_dense_sub_ld(lc(axes, k, k), lc(t3, k, k), lm(candidate, k, k)));
      normalize_axes(candidate, k, k);
      CK(inverse_transpose(candidate, k, cand_inverse, &ok));
      if (!ok) continue;
      CK(datamunge_linalg_dense_matmul_ld(lc(scaled, p, k), lc(cand_inverse, k, k), lm(cand_pattern, p, k)));
      const long double candidate_value = oblimin_criterion(cand_pattern, p, k, gamma, row_sq, col_sq, cand_derivative);
      const long double decrease = value - candidate_value;
      const long double required_decrease = .5L * step * squared_norm;
      if (!(decrease >= required_decrease && decrease > 0)) {
        const long double magnitude = fabsl(value);
        const long double rounding = 32 * LDBL_EPSILON * (1.0L < magnitude ? magnitude : 1.0L);
        if (!(fabsl(decrease) <= rounding && required_decrease <= rounding)) continue;
        long double candidate_norm;
        CK(projected_gradient(candidate, cand_inverse, cand_pattern, cand_derivative, p, k, t1, t2, t4,
                              cand_gradient, &candidate_norm));
        if (!(candidate_norm < squared_norm)) continue;
      }
      memcpy(axes, candidate, k * k * sizeof *axes);
      memcpy(inverse, cand_inverse, k * k * sizeof *inverse);
      memcpy(pattern, cand_pattern, p * k * sizeof *pattern);
      value = candidate_value;
      memcpy(derivative, cand_derivative, p * k * sizeof *derivative);
      accepted = true;
      break;
    }
    if (!accepted) break;
  }
  st = rotation_result(pattern, axes, p, k, scale, out_pattern, out_structure, out_phi);
  *converged = false;
done:
  datamunge_free(scaled);
  datamunge_free(kk);
  datamunge_free(pk);
  datamunge_free(rows);
  datamunge_free(orthogonal);
  return st;
}

datamunge_status datamunge_stats_promax(datamunge_cmat_f64 loadings, double power, size_t max_iter, double tolerance,
                                        double* out_pattern, double* out_structure, double* out_phi,
                                        bool* converged) {
  if (!(power > 1) || !isfinite(power))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "promax: power must be finite and greater than one");
  const size_t p = loadings.rows, k = loadings.cols;
  long double* scaled = ld_alloc(p * k);
  if (!scaled) return no_memory();
  double scale = 0;
  datamunge_status st = rotation_input(loadings, max_iter, tolerance, scaled, &scale);
  if (st != DATAMUNGE_OK || k == 1) {
    if (st == DATAMUNGE_OK) trivial_rotation(loadings, out_pattern, out_structure, out_phi, converged);
    datamunge_free(scaled);
    return st;
  }
  double* orthogonal = d_alloc(p * k);
  long double* U = ld_alloc(p * k);
  long double* sv = ld_alloc(k);
  long double* V = ld_alloc(k * k);
  long double* transform = ld_alloc(k * k);
  long double* axes = ld_alloc(k * k);
  long double* inverse = ld_alloc(k * k);
  long double* target = ld_alloc(p);
  long double* weights = ld_alloc(k);
  long double* pattern = ld_alloc(p * k);
  if (!orthogonal || !U || !sv || !V || !transform || !axes || !inverse || !target || !weights || !pattern) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < p * k; ++i) orthogonal[i] = (double)scaled[i];
  bool rotated_converged = false;
  CK(varimax(orthogonal, p, k, max_iter, tolerance, NULL, &rotated_converged));
  for (size_t i = 0; i < p * k; ++i) scaled[i] = orthogonal[i];
  CK(rotation_svd(scaled, p, k, U, sv, V));
  for (size_t j = 0; j < k; ++j) {
    long double largest = 0;
    for (size_t i = 0; i < p; ++i) {
      const long double a = fabsl(scaled[i * k + j]);
      largest = largest < a ? a : largest;
    }
    for (size_t i = 0; i < p; ++i) {
      const long double value = scaled[i * k + j];
      target[i] = copysignl(powl(fabsl(value) / largest, (long double)power), value);
    }
    CK(datamunge_linalg_SVDDecomposition_solve_ld(lc(U, p, k), sv, lc(V, k, k), -1.0L,
                                                  datamunge_cvec_ld_of(target, p), datamunge_vec_ld_of(weights, k)));
    for (size_t i = 0; i < k; ++i) transform[i * k + j] = weights[i];
  }
  int ok = 0;
  CK(inverse_transpose(transform, k, axes, &ok));
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "promax: the target gives numerically singular axes");
    goto done;
  }
  normalize_axes(axes, k, k);
  CK(inverse_transpose(axes, k, inverse, &ok));
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "promax: standardized axes are numerically singular");
    goto done;
  }
  CK(datamunge_linalg_dense_matmul_ld(lc(scaled, p, k), lc(inverse, k, k), lm(pattern, p, k)));
  CK(rotation_result(pattern, axes, p, k, scale, out_pattern, out_structure, out_phi));
  *converged = rotated_converged;
done:
  datamunge_free(scaled);
  datamunge_free(orthogonal);
  datamunge_free(U);
  datamunge_free(sv);
  datamunge_free(V);
  datamunge_free(transform);
  datamunge_free(axes);
  datamunge_free(inverse);
  datamunge_free(target);
  datamunge_free(weights);
  datamunge_free(pattern);
  return st;
}

datamunge_status datamunge_stats_covariance_residual_rms(datamunge_cmat_f64 observed, datamunge_cmat_f64 reproduced,
                                                         double* out) {
  const size_t p = observed.rows;
  if (observed.cols != p || reproduced.rows != p || reproduced.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariance_residual_rms: equal square matrices required");
  long double sum = 0;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) {
      DATAMUNGE_TRY(finite_fa(at(observed, i, j), NULL));
      DATAMUNGE_TRY(finite_fa(at(reproduced, i, j), NULL));
      const long double e = (long double)at(observed, i, j) - at(reproduced, i, j);
      if (i != j) sum += e * e;
    }
  if (p < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  return finite_fa(sqrtl(sum / ((long double)p * (p - 1))), out);
}

datamunge_status datamunge_stats_factor_model_sample(datamunge_cmat_f64 L, const double* uniqueness, size_t nu,
                                                     size_t observations, uint64_t seed, double* out) {
  const size_t p = L.rows, k = L.cols;
  if (p == 0 || k == 0 || nu != p || observations < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "factor_model_sample: positive dimensions, matching uniqueness and n>=2 required");
  double* noise = d_alloc(p);
  double* f = d_alloc(k);
  datamunge_status st = DATAMUNGE_OK;
  if (!noise || !f) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    double u;
    CK(finite_fa(uniqueness[j], &u));
    if (u < 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factor_model_sample: nonnegative uniqueness required");
      goto done;
    }
    noise[j] = sqrt(uniqueness[j]);
    for (size_t c = 0; c < k; ++c) CK(finite_fa(at(L, j, c), NULL));
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = 0; i < observations; ++i) {
    for (size_t c = 0; c < k; ++c) CK(datamunge_random_normal(&source, &f[c]));
    for (size_t j = 0; j < p; ++j) {
      double e;
      CK(datamunge_random_normal(&source, &e));
      long double x = (long double)noise[j] * e;
      for (size_t c = 0; c < k; ++c) x += (long double)at(L, j, c) * f[c];
      CK(finite_fa(x, &out[j * observations + i]));
    }
  }
done:
  datamunge_free(noise);
  datamunge_free(f);
  return st;
}

datamunge_status datamunge_stats_factor_analysis_covariance(datamunge_cmat_f64 L, const double* uniqueness,
                                                            datamunge_mat_f64 out) {
  const size_t p = L.rows;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = i; j < p; ++j) {
      long double sum = 0;
      for (size_t c = 0; c < L.cols; ++c) sum += (long double)at(L, i, c) * at(L, j, c);
      DATAMUNGE_TRY(finite_fa(sum, at_mut(out, i, j)));
      *at_mut(out, j, i) = *at_mut(out, i, j);
    }
  if (uniqueness)
    for (size_t j = 0; j < p; ++j)
      DATAMUNGE_TRY(finite_fa((long double)*at_mut(out, j, j) + uniqueness[j], at_mut(out, j, j)));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_factor_analysis_residual(datamunge_cmat_f64 observed, datamunge_cmat_f64 fitted,
                                                          datamunge_mat_f64 out) {
  for (size_t i = 0; i < observed.rows; ++i)
    for (size_t j = 0; j < observed.cols; ++j) {
      if (j < i) {
        *at_mut(out, i, j) = 0;
        continue;
      }
      DATAMUNGE_TRY(finite_fa((long double)at(observed, i, j) - at(fitted, i, j), at_mut(out, i, j)));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_factor_analysis_variance_table(datamunge_cmat_f64 cov, const double* communalities,
                                                                double* raw, double* heywood, double* fraction) {
  for (size_t j = 0; j < cov.rows; ++j) {
    const double v = at(cov, j, j), h = communalities[j];
    raw[j] = v - h;
    heywood[j] = h - v > 64 * DBL_EPSILON * (h < v ? v : h) ? 1 : 0;
    DATAMUNGE_TRY(finite_fa((long double)h / v, &fraction[j]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_factor_analysis_diagnostics(datamunge_cmat_f64 cov, datamunge_cmat_f64 L,
                                                             const double* communalities, double out[6]) {
  const size_t p = L.rows, k = L.cols;
  const long double df = ((long double)(p - k) * (p - k) - p - k) / 2;
  long double common = 0;
  double excess = 0;
  for (size_t j = 0; j < p; ++j) {
    common += communalities[j];
    const double e = communalities[j] - at(cov, j, j);
    excess = excess < e ? e : excess;
  }
  long double criterion = 0;
  for (size_t c = 0; c < k; ++c) {
    long double sum = 0, square = 0;
    for (size_t j = 0; j < p; ++j) {
      const long double q =
          communalities[j] > 0 ? (long double)at(L, j, c) * at(L, j, c) / communalities[j] : 0;
      sum += q;
      square += q * q;
    }
    criterion += square - sum * sum / p;
  }
  DATAMUNGE_TRY(finite_fa(df, &out[0]));
  out[1] = (double)datamunge_stats_factor_analysis_heywood_count(cov, L);
  double* fitted = d_alloc(p * p);
  if (!fitted) return no_memory();
  datamunge_status st = datamunge_stats_factor_analysis_covariance(L, NULL, datamunge_mat_f64_of(fitted, p, p));
  if (st == DATAMUNGE_OK) st = datamunge_stats_covariance_residual_rms(cov, cm(fitted, p, p), &out[2]);
  datamunge_free(fitted);
  DATAMUNGE_TRY(st);
  out[3] = excess;
  DATAMUNGE_TRY(finite_fa(common, &out[4]));
  return finite_fa(criterion, &out[5]);
}

/** @brief Stable merge sort of @p idx by key (descending when @p descending). */
static void sort_by_key(size_t* idx, size_t* tmp, size_t n, const double* key, int descending) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) {
        const double x = key[idx[a]], y = key[idx[b]];
        const int take_b = descending ? x < y : y < x;
        tmp[o++] = take_b ? idx[b++] : idx[a++];
      }
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

void datamunge_stats_FactorAnalysisResult_free(datamunge_stats_FactorAnalysisResult* r) {
  if (!r) return;
  void* arrays[] = {r->kept_rows,     r->mean,          r->scale,          r->covariance,
                    r->loadings,      r->variance_explained, r->communalities, r->uniquenesses,
                    r->scores,        r->history_heywood, r->history_change, r->history_rms,
                    r->history_communality};
  for (size_t i = 0; i < sizeof arrays / sizeof *arrays; ++i) datamunge_free(arrays[i]);
  memset(r, 0, sizeof *r);
}

/** @brief Whether @p t holds exactly the NUL-terminated @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
}

datamunge_status datamunge_stats_factor_analysis_check(size_t features, const datamunge_stats_FactorAnalysisOptions* o) {
  if (features == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: feature_columns must not be empty");
  if (o->n_factors == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: n_factors must be at least 1");
  if (!text_is(o->rotation, "none") && !text_is(o->rotation, "varimax"))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: rotation must be 'none' or 'varimax'");
  if (o->max_iter == 0 || !isfinite(o->tol) || o->tol <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "FactorAnalysis: positive iteration limit and finite positive tolerance required");
  return DATAMUNGE_OK;
}

/** @brief Grows the history arrays of @p r to hold at least @p need entries. */
static datamunge_status grow_history(datamunge_stats_FactorAnalysisResult* r, size_t* cap, size_t need, size_t p) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 32;
  if (next < need) next = need;
  size_t* hh = datamunge_realloc(r->history_heywood, next * sizeof *hh);
  if (hh) r->history_heywood = hh;
  double* hc = datamunge_realloc(r->history_change, next * sizeof *hc);
  if (hc) r->history_change = hc;
  double* hr = datamunge_realloc(r->history_rms, next * sizeof *hr);
  if (hr) r->history_rms = hr;
  double* hm = next > SIZE_MAX / sizeof(double) / p ? NULL : datamunge_realloc(r->history_communality, next * p * sizeof *hm);
  if (hm) r->history_communality = hm;
  if (!hh || !hc || !hr || !hm) return no_memory();
  *cap = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_factor_analysis_fit(const double* const* values, const uint8_t* const* valid, size_t p,
                                                     size_t nrows, const datamunge_stats_FactorAnalysisOptions* o,
                                                     datamunge_stats_FactorAnalysisResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_factor_analysis_check(p, o));
  datamunge_status st = DATAMUNGE_OK;
  double *Xc = NULL, *Cinv = NULL, *comm = NULL, *L = NULL, *reduced = NULL, *ev = NULL, *vec = NULL, *LLt = NULL,
         *ss = NULL, *B = NULL;
  size_t *order = NULL, *tmp = NULL;
  out->kept_rows = datamunge_alloc((nrows ? nrows : 1) * sizeof(size_t));
  if (!out->kept_rows) {
    st = no_memory();
    goto done;
  }
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int complete = 1;
    for (size_t j = 0; j < p && complete; ++j)
      if (valid && valid[j] && !valid[j][i]) complete = 0;
    if (complete) out->kept_rows[n++] = i;
  }
  const size_t k = o->n_factors;
  if (n < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: fewer than 2 complete observations");
    goto done;
  }
  if (k > p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: n_factors must not exceed the number of features");
    goto done;
  }
  out->observations = n;
  out->features = p;
  out->n_factors = k;
  const size_t* kept = out->kept_rows;
  Xc = d_alloc(n * p);
  out->mean = d_alloc(p);
  out->scale = d_alloc(p);
  out->covariance = d_alloc(p * p);
  out->loadings = d_alloc(p * k);
  out->variance_explained = d_alloc(k);
  out->communalities = d_alloc(p);
  out->uniquenesses = d_alloc(p);
  out->scores = d_alloc(n * k);
  Cinv = d_alloc(p * p);
  comm = d_alloc(p);
  L = d_alloc(p * k);
  reduced = d_alloc(p * p);
  ev = d_alloc(p);
  vec = d_alloc(p * p);
  LLt = d_alloc(p * p);
  ss = d_alloc(k);
  B = d_alloc(p * k);
  order = datamunge_alloc(k * sizeof *order);
  tmp = datamunge_alloc(k * sizeof *tmp);
  if (!Xc || !out->mean || !out->scale || !out->covariance || !out->loadings || !out->variance_explained ||
      !out->communalities || !out->uniquenesses || !out->scores || !Cinv || !comm || !L || !reduced || !ev || !vec ||
      !LLt || !ss || !B || !order || !tmp) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    out->scale[j] = 1;
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) {
      double v;
      CK(finite_fa(values[j][kept[i]], &v));
      sum += v;
    }
    CK(finite_fa(sum / n, &out->mean[j]));
    long double sq = 0;
    for (size_t i = 0; i < n; ++i) {
      CK(finite_fa((long double)values[j][kept[i]] - out->mean[j], &Xc[i * p + j]));
      sq += (long double)Xc[i * p + j] * Xc[i * p + j];
    }
    if (!(sq > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: each selected feature needs positive sample variance");
      goto done;
    }
    if (o->standardize) {
      CK(finite_fa(sqrtl(sq / (n - 1)), &out->scale[j]));
      if (!(out->scale[j] > 0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: unrepresentable scale");
        goto done;
      }
      for (size_t i = 0; i < n; ++i) CK(finite_fa((long double)Xc[i * p + j] / out->scale[j], &Xc[i * p + j]));
    }
  }
  double* C = out->covariance;
  for (size_t a = 0; a < p; ++a)
    for (size_t b = a; b < p; ++b) {
      long double sum = 0;
      for (size_t i = 0; i < n; ++i) sum += (long double)Xc[i * p + a] * Xc[i * p + b];
      CK(finite_fa(sum / (n - 1), &C[a * p + b]));
      C[b * p + a] = C[a * p + b];
    }
  out->total_variance = 0;
  for (size_t j = 0; j < p; ++j) {
    if (!(C[j * p + j] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis: unrepresentable positive variance");
      goto done;
    }
    CK(finite_fa((long double)out->total_variance + C[j * p + j], &out->total_variance));
  }
  CK(symmetric_inverse(C, p, Cinv));
  for (size_t j = 0; j < p; ++j) {
    double smc;
    CK(finite_fa(1.0L - 1.0L / ((long double)Cinv[j * p + j] * C[j * p + j]), &smc));
    const double t = smc < 0.0 ? 0.0 : smc;
    comm[j] = C[j * p + j] * (1.0 < t ? 1.0 : t);
  }
  for (size_t i = 0; i < p * k; ++i) L[i] = 0.0;
  out->converged = false;
  out->iterations = 0;
  size_t cap = 0;
  for (size_t iter = 0; iter < o->max_iter; ++iter) {
    memcpy(reduced, C, p * p * sizeof *reduced);
    for (size_t j = 0; j < p; ++j) reduced[j * p + j] = comm[j];
    CK(scaled_eigen(reduced, p, ev, vec));
    for (size_t c = 0; c < k; ++c) {
      const double lambda = ev[c] < 0.0 ? 0.0 : ev[c];
      const double s = sqrt(lambda);
      for (size_t j = 0; j < p; ++j) L[j * k + c] = vec[j * p + c] * s;
    }
    double max_change = 0.0;
    for (size_t j = 0; j < p; ++j) {
      double h2 = 0.0;
      for (size_t c = 0; c < k; ++c) h2 += L[j * k + c] * L[j * k + c];
      const double t = h2 < 0.0 ? 0.0 : h2, cjj = C[j * p + j];
      h2 = cjj < t ? cjj : t;
      const double d = fabs(h2 - comm[j]);
      max_change = max_change < d ? d : max_change;
      comm[j] = h2;
    }
    const size_t h = out->iterations;
    CK(grow_history(out, &cap, h + 1, p));
    out->history_change[h] = max_change;
    out->history_heywood[h] = datamunge_stats_factor_analysis_heywood_count(cm(C, p, p), cm(L, p, k));
    datamunge_mat_f64 lt = datamunge_mat_f64_of(B, k, p);
    CK(datamunge_linalg_dense_transpose_f64(cm(L, p, k), lt));
    CK(datamunge_linalg_dense_matmul_f64(cm(L, p, k), cm(B, k, p), datamunge_mat_f64_of(LLt, p, p)));
    CK(datamunge_stats_covariance_residual_rms(cm(C, p, p), cm(LLt, p, p), &out->history_rms[h]));
    memcpy(out->history_communality + h * p, comm, p * sizeof *comm);
    out->iterations = iter + 1;
    if (max_change < o->tol) {
      out->converged = true;
      break;
    }
  }
  if (text_is(o->rotation, "varimax")) {
    bool ignored;
    CK(varimax(L, p, k, o->max_iter, o->tol, NULL, &ignored));
  }
  for (size_t c = 0; c < k; ++c) {
    ss[c] = 0.0;
    for (size_t j = 0; j < p; ++j) ss[c] += L[j * k + c] * L[j * k + c];
    order[c] = c;
  }
  sort_by_key(order, tmp, k, ss, 1);
  for (size_t c = 0; c < k; ++c) {
    size_t argmax = 0;
    double best = 0.0;
    for (size_t j = 0; j < p; ++j)
      if (fabs(L[j * k + order[c]]) > best) {
        best = fabs(L[j * k + order[c]]);
        argmax = j;
      }
    const double sign = (L[argmax * k + order[c]] < 0.0) ? -1.0 : 1.0;
    for (size_t j = 0; j < p; ++j) out->loadings[j * k + c] = sign * L[j * k + order[c]];
    out->variance_explained[c] = ss[order[c]];
  }
  for (size_t j = 0; j < p; ++j) {
    double h2 = 0.0;
    for (size_t c = 0; c < k; ++c)
      CK(finite_fa((long double)h2 + (long double)out->loadings[j * k + c] * out->loadings[j * k + c], &h2));
    out->communalities[j] = h2;
    const double u = C[j * p + j] - h2;
    out->uniquenesses[j] = u < 0.0 ? 0.0 : u;
  }
  CK(datamunge_linalg_dense_matmul_f64(cm(Cinv, p, p), cm(out->loadings, p, k), datamunge_mat_f64_of(B, p, k)));
  CK(datamunge_linalg_dense_matmul_f64(cm(Xc, n, p), cm(B, p, k), datamunge_mat_f64_of(out->scores, n, k)));
  for (size_t i = 0; i < n * k; ++i) CK(finite_fa(out->scores[i], NULL));
done:
  datamunge_free(Xc);
  datamunge_free(Cinv);
  datamunge_free(comm);
  datamunge_free(L);
  datamunge_free(reduced);
  datamunge_free(ev);
  datamunge_free(vec);
  datamunge_free(LLt);
  datamunge_free(ss);
  datamunge_free(B);
  datamunge_free(order);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) datamunge_stats_FactorAnalysisResult_free(out);
  return st;
}

/* ------------------------------------------------------------------ plots */

/** @brief Bytewise ordering of two texts (as std::string's operator<). */
static int text_less(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  return c < 0 || (c == 0 && a.size < b.size);
}

/** @brief Whether two texts hold the same bytes. */
static int text_equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Stable merge sort of @p idx (n entries) by labels[idx]; @p tmp is n scratch. */
static void sort_by_label(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = text_less(labels[idx[b]], labels[idx[a]]) ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/** @brief Entry (i, j) of a view. */

/** @brief How embedding_plot() labels and checks a figure. */
typedef struct EmbeddingPlotStyle {
  const char* title;       /**< Plot title. */
  const char* range_error; /**< OUT_OF_RANGE message for a bad component. */
  const char* label_error; /**< INVALID_ARGUMENT message for a label count mismatch. */
  const char* axis_format; /**< Axis label format taking the 1-based component (%zu) and, when
                            *   the plot has shares, the component's percentage (%f). */
  const char* ungrouped;   /**< Label of the ungrouped layer. */
  int markers;             /**< Whether groups also get the class marker shapes. */
} EmbeddingPlotStyle;

/** @brief Scatter of columns cx, cy of @p m: one layer, or one per sorted distinct label. */
static datamunge_status embedding_plot(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 m, size_t cx, size_t cy,
                                       const datamunge_text* labels, size_t nlabels, const EmbeddingPlotStyle* style,
                                       const double* share) {
  const size_t n = m.rows;
  if (cx >= m.cols || cy >= m.cols) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s", style->range_error);
  if (labels && nlabels != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", style->label_error);
  const size_t cap = n ? n : 1;
  double* xs = datamunge_alloc(cap * sizeof *xs);
  double* ys = datamunge_alloc(cap * sizeof *ys);
  size_t* idx = datamunge_alloc(cap * sizeof *idx);
  size_t* tmp = datamunge_alloc(cap * sizeof *tmp);
  datamunge_status st = DATAMUNGE_OK;
  if (!xs || !ys || !idx || !tmp) {
    st = no_memory();
    goto done;
  }
  if (!labels) {
    for (size_t i = 0; i < n; ++i) {
      xs[i] = at(m, i, cx);
      ys[i] = at(m, i, cy);
    }
    st = datamunge_plot_points(p, xs, n, ys, n, datamunge_text_of(style->ungrouped), datamunge_plot_class_color(0), 4.0);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    sort_by_label(idx, tmp, n, labels);
    size_t g = 0;
    for (size_t s = 0; s < n; ++s) {
      if (s > 0 && text_equal(labels[idx[s]], labels[idx[s - 1]])) continue;
      const datamunge_text group = labels[idx[s]];
      size_t k = 0;
      for (size_t i = 0; i < n; ++i) {
        if (!text_equal(labels[i], group)) continue;
        xs[k] = at(m, i, cx);
        ys[k] = at(m, i, cy);
        ++k;
      }
      st = datamunge_plot_points(p, xs, k, ys, k, group, datamunge_plot_class_color(g), 4.0);
      if (st == DATAMUNGE_OK && style->markers) st = datamunge_plot_marker(p, datamunge_plot_class_marker(g));
      if (st != DATAMUNGE_OK) goto done;
      ++g;
    }
  }
  {
    char bx[64], by[64];
    datamunge_text_snprintf(bx, sizeof bx, style->axis_format, cx + 1, share ? share[cx] * 100.0 : 0.0);
    datamunge_text_snprintf(by, sizeof by, style->axis_format, cy + 1, share ? share[cy] * 100.0 : 0.0);
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(style->title));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(bx));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(by));
  }
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_stats_factor_analysis_plot_scores(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 scores,
                                                             size_t factor_x, size_t factor_y,
                                                             const datamunge_text* labels, size_t nlabels) {
  static const EmbeddingPlotStyle style = {
      "Factor Analysis Scores", "FactorAnalysis::plot_scores factor index out of range",
      "FactorAnalysis::plot_scores: group_labels must have one entry per fitted observation", "Factor %zu",
      "observations", 0};
  static const datamunge_text none = {NULL, 0};
  if (factor_x >= scores.cols || factor_y >= scores.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s", style.range_error);
  if (nlabels != scores.rows || (nlabels && !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", style.label_error);
  return embedding_plot(p, scores, factor_x, factor_y, labels ? labels : &none, nlabels, &style, NULL);
}

datamunge_status datamunge_stats_factor_analysis_plot_loadings(datamunge_plot_PlotBuilder* p,
                                                               datamunge_cmat_f64 loadings, size_t factor_x,
                                                               size_t factor_y, const datamunge_text* names,
                                                               bool unit_circle) {
  const size_t n = loadings.rows;
  if (factor_x >= loadings.cols || factor_y >= loadings.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "FactorAnalysis::plot_loadings factor index out of range");
  if (factor_x == factor_y)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FactorAnalysis::plot_loadings needs distinct factors");
  const datamunge_plot_RGB grid = {203, 213, 225, 1.0}, ink = {17, 24, 39, 1.0}, leader = {148, 163, 184, 1.0};
  const datamunge_text empty = {"", 0};
  double* lx = d_alloc(n);
  double* ly = d_alloc(n);
  size_t* idx = datamunge_alloc((n ? n : 1) * sizeof *idx);
  size_t* tmp = datamunge_alloc((n ? n : 1) * sizeof *tmp);
  datamunge_status st = DATAMUNGE_OK;
  if (!lx || !ly || !idx || !tmp) {
    st = no_memory();
    goto done;
  }
  if (unit_circle) {
    double cx[101], cy[101];
    for (size_t t = 0; t <= 100; ++t) {
      const double a = 2.0 * 3.141592653589793 * (double)t / 100.0;
      cx[t] = cos(a);
      cy[t] = sin(a);
    }
    CK(datamunge_plot_line(p, cx, 101, cy, 101, empty, grid, 2.0));
  }
  CK(datamunge_plot_abline(p, 0.0, 0.0, grid, 1.0));
  CK(datamunge_plot_abline_v(p, 0.0, grid, 1.0));
  for (size_t j = 0; j < n; ++j) {
    lx[j] = at(loadings, j, factor_x);
    ly[j] = at(loadings, j, factor_y);
    idx[j] = j;
  }
  const datamunge_plot_RGB* palette = NULL;
  datamunge_plot_class_palette(&palette);
  CK(datamunge_plot_points(p, lx, n, ly, n, empty, palette[0], 6.0));
  sort_by_key(idx, tmp, n, ly, 0);
  double last = -INFINITY, yscale = 0;
  for (size_t j = 0; j < n; ++j) yscale = yscale < fabs(ly[j]) ? fabs(ly[j]) : yscale;
  const double floor = unit_circle ? 1. : 1e-12;
  const double gap = .11 * (yscale < floor ? floor : yscale);
  for (size_t s = 0; s < n; ++s) {
    const size_t j = idx[s];
    const double raised = ly[j] + gap * .4, stacked = last + gap;
    const double y = raised < stacked ? stacked : raised;
    last = y;
    const double x = lx[j] + gap * .5;
    CK(datamunge_plot_text(p, x, y, names[j], ink, 12.0, 0.5));
    if (fabs(y - ly[j]) > gap * .8) {
      const double sx[2] = {lx[j], x}, sy[2] = {ly[j], y};
      CK(datamunge_plot_line(p, sx, 2, sy, 2, empty, leader, 2.0));
    }
  }
  {
    char bx[64], by[64];
    datamunge_text_snprintf(bx, sizeof bx, "Factor %zu", factor_x + 1);
    datamunge_text_snprintf(by, sizeof by, "Factor %zu", factor_y + 1);
    CK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Factor Loadings")));
    CK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(bx)));
    CK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(by)));
  }
done:
  datamunge_free(lx);
  datamunge_free(ly);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}
