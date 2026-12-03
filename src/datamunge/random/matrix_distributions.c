/** @file matrix_distributions.c
 *  @brief Literal C port of matrix_distributions.cpp (long double factors through the linalg
 *         ld kernels). */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/matrix_distributions.h>

#include <float.h>
#include <math.h>
#include <string.h>

#include "kernels.h"

#define LN2_L 0.693147180559945309417232121458176568L
#define PI_L 3.141592653589793238462643383279502884L

#define AT(m, i, j) (m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride]

/* An owned row-major n x n long double matrix. */
typedef struct LMat {
  long double* data;
  size_t n;
} LMat;

static datamunge_status lmat_new(size_t n, LMat* m) {
  m->n = n;
  m->data = (long double*)datamunge_alloc((n ? n * n : 1) * sizeof *m->data);
  if (!m->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "Wishart: out of memory");
  for (size_t i = 0; i < n * n; ++i) m->data[i] = 0;
  return DATAMUNGE_OK;
}

static void lmat_free(LMat* m) {
  datamunge_free(m->data);
  m->data = NULL;
}

#define L(m, i, j) (m).data[(i) * (m).n + (j)]

static datamunge_cmat_ld lmat_c(const LMat* m) { return datamunge_cmat_ld_of(m->data, m->n, m->n); }
static datamunge_mat_ld lmat_v(LMat* m) { return datamunge_mat_ld_of(m->data, m->n, m->n); }

static datamunge_status check_df(double df, size_t dimension) {
  if (dimension == 0 || !isfinite(df) || !((long double)df > dimension - 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Wishart: degrees of freedom must be finite and greater than dimension minus one");
  return DATAMUNGE_OK;
}

/* The long double Cholesky factor of a finite symmetric positive-definite matrix. */
static datamunge_status positive_factor(datamunge_cmat_f64 matrix, LMat* factor) {
  const size_t n = matrix.rows;
  factor->data = NULL;
  if (n == 0 || matrix.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wishart: matrices must be nonempty and square");
  LMat widened;
  DATAMUNGE_TRY(lmat_new(n, &widened));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      if (!isfinite(AT(matrix, i, j)) || AT(matrix, i, j) != AT(matrix, j, i)) {
        lmat_free(&widened);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wishart: matrices must have finite symmetric entries");
      }
      L(widened, i, j) = L(widened, j, i) = AT(matrix, i, j);
    }
  datamunge_status status = lmat_new(n, factor);
  int ok = 0;
  if (status == DATAMUNGE_OK) status = datamunge_linalg_cholesky_ld(lmat_c(&widened), lmat_v(factor), &ok);
  lmat_free(&widened);
  if (status == DATAMUNGE_OK && !ok)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wishart: matrices must be positive definite");
  if (status != DATAMUNGE_OK) lmat_free(factor);
  return status;
}

/* lower^{-1} rhs, in place (forward substitution column by column). */
static void solve_lower(const LMat* lower, LMat* rhs) {
  for (size_t i = 0; i < rhs->n; ++i)
    for (size_t j = 0; j < rhs->n; ++j) {
      long double value = L(*rhs, i, j);
      for (size_t k = 0; k < i; ++k) value -= L(*lower, i, k) * L(*rhs, k, j);
      L(*rhs, i, j) = value / L(*lower, i, i);
    }
}

static long double half_log_determinant(const LMat* lower) {
  long double result = 0;
  for (size_t i = 0; i < lower->n; ++i) result += logl(L(*lower, i, i));
  return result;
}

static long double chi_square_log_pdf(long double value, long double df) {
  const long double shape = df / 2;
  const long double log_value = logl(value);
  if (shape < 10000) return (shape - 1) * log_value - value / 2 - lgammal(shape) - shape * LN2_L;
  const long double delta = (value - df) / df;
  const long double deviance = delta < -.5L ? delta - (log_value - logl(df)) : datamunge_random_gamma_divergence(delta);
  const long double inv_shape = 1 / shape;
  return .5L * logl(shape / (2 * PI_L)) - log_value - shape * deviance -
         inv_shape * (1.L / 12 - inv_shape * inv_shape / 360);
}

static long double bartlett_log_pdf(const LMat* factor, long double df) {
  const size_t n = factor->n;
  const long double log_normal_constant = .5L * logl(2 * PI_L);
  long double result = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double pivot = L(*factor, i, i);
    result += chi_square_log_pdf(pivot * pivot, df - i) - (n - i - 1) * logl(pivot);
    for (size_t j = 0; j < i; ++j) result -= L(*factor, i, j) * L(*factor, i, j) / 2 + log_normal_constant;
  }
  return result;
}

static datamunge_status bartlett_draw(datamunge_random_Source* source, long double df, size_t dimension,
                                      LMat* factor) {
  DATAMUNGE_TRY(lmat_new(dimension, factor));
  for (size_t i = 0; i < dimension; ++i) {
    long double log_gamma = 0;
    datamunge_status status = datamunge_random_gamma_draw_log(source, (df - i) / 2, 1, &log_gamma);
    if (status == DATAMUNGE_OK) {
      L(*factor, i, i) = expl((LN2_L + log_gamma) / 2);
      if (!(L(*factor, i, i) > 0) || !isfinite(L(*factor, i, i)))
        status = datamunge_error(DATAMUNGE_OVERFLOW, "Wishart: Bartlett diagonal is outside the representable range");
    }
    for (size_t j = 0; j < i && status == DATAMUNGE_OK; ++j) {
      double z = 0;
      status = datamunge_random_normal(source, &z);
      L(*factor, i, j) = z;
    }
    if (status != DATAMUNGE_OK) {
      lmat_free(factor);
      return status;
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status rounded_gram(const LMat* factor, datamunge_mat_f64 out) {
  const size_t n = factor->n;
  if (out.rows != n || out.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wishart: output must be n x n");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      long double dot = 0;
      for (size_t k = 0; k < n; ++k) dot += L(*factor, i, k) * L(*factor, j, k);
      if (!isfinite(dot) || fabsl(dot) > DBL_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "Wishart: draw exceeds the finite double range");
      AT(out, i, j) = AT(out, j, i) = (double)dot;
    }
  LMat check;
  const datamunge_status status = positive_factor(datamunge_mat_f64_const(out), &check);
  lmat_free(&check);
  if (status == DATAMUNGE_INVALID_ARGUMENT)
    return datamunge_error(DATAMUNGE_OVERFLOW,
                           "Wishart: draw cannot be represented as a positive-definite double matrix");
  return status;
}

static datamunge_status log_pdf(datamunge_cmat_f64 value, double df, datamunge_cmat_f64 scale, int inverse,
                                double* out) {
  const size_t n = scale.rows;
  DATAMUNGE_TRY(check_df(df, n));
  if (value.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, inverse
                                                           ? "inverse-Wishart: value and scale must have the same dimensions"
                                                           : "Wishart: value and scale must have the same dimensions");
  LMat scale_factor, value_factor;
  DATAMUNGE_TRY(positive_factor(scale, &scale_factor));
  datamunge_status status = positive_factor(value, &value_factor);
  if (status != DATAMUNGE_OK) {
    lmat_free(&scale_factor);
    return status;
  }
  long double log_density = 0;
  if (n == 1) {
    log_density = inverse ? chi_square_log_pdf((long double)AT(scale, 0, 0) / AT(value, 0, 0), df)
                          : chi_square_log_pdf((long double)AT(value, 0, 0) / AT(scale, 0, 0), df);
  } else {
    /* The congruence of the inverse has the same determinant and trace as the Gram matrix of
     * the triangular solve. */
    LMat solved;
    status = lmat_new(n, &solved);
    if (status == DATAMUNGE_OK) {
      memcpy(solved.data, inverse ? scale_factor.data : value_factor.data, n * n * sizeof *solved.data);
      solve_lower(inverse ? &value_factor : &scale_factor, &solved);
      log_density = bartlett_log_pdf(&solved, df);
      lmat_free(&solved);
    }
  }
  if (status == DATAMUNGE_OK)
    *out = inverse ? (double)(log_density + (n + 1) * (half_log_determinant(&scale_factor) -
                                                       2 * half_log_determinant(&value_factor)))
                   : (double)(log_density - (n + 1) * half_log_determinant(&scale_factor));
  lmat_free(&scale_factor);
  lmat_free(&value_factor);
  return status;
}

datamunge_status datamunge_random_wishart_log_pdf(datamunge_cmat_f64 value, double df, datamunge_cmat_f64 scale,
                                                  double* out) {
  return log_pdf(value, df, scale, 0, out);
}

datamunge_status datamunge_random_inverse_wishart_log_pdf(datamunge_cmat_f64 value, double df,
                                                          datamunge_cmat_f64 scale, double* out) {
  return log_pdf(value, df, scale, 1, out);
}

datamunge_status datamunge_random_wishart_sample(datamunge_random_Source* source, double df, datamunge_cmat_f64 scale,
                                                 datamunge_mat_f64 out) {
  DATAMUNGE_TRY(check_df(df, scale.rows));
  LMat factor, bartlett, product;
  DATAMUNGE_TRY(positive_factor(scale, &factor));
  datamunge_status status = bartlett_draw(source, df, scale.rows, &bartlett);
  if (status == DATAMUNGE_OK) {
    status = lmat_new(factor.n, &product);
    if (status == DATAMUNGE_OK) {
      status = datamunge_linalg_dense_matmul_ld(lmat_c(&factor), lmat_c(&bartlett), lmat_v(&product));
      if (status == DATAMUNGE_OK) status = rounded_gram(&product, out);
      lmat_free(&product);
    }
    lmat_free(&bartlett);
  }
  lmat_free(&factor);
  return status;
}

datamunge_status datamunge_random_inverse_wishart_sample(datamunge_random_Source* source, double df,
                                                         datamunge_cmat_f64 scale, datamunge_mat_f64 out) {
  DATAMUNGE_TRY(check_df(df, scale.rows));
  LMat factor, bartlett, solved, result;
  DATAMUNGE_TRY(positive_factor(scale, &factor));
  datamunge_status status = bartlett_draw(source, df, scale.rows, &bartlett);
  if (status == DATAMUNGE_OK) {
    const size_t n = factor.n;
    status = lmat_new(n, &solved);
    if (status == DATAMUNGE_OK) {
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) L(solved, i, j) = L(factor, j, i); /* factor transposed */
      solve_lower(&bartlett, &solved);
      status = lmat_new(n, &result);
      if (status == DATAMUNGE_OK) {
        for (size_t i = 0; i < n; ++i)
          for (size_t j = 0; j < n; ++j) L(result, i, j) = L(solved, j, i);
        status = rounded_gram(&result, out);
        lmat_free(&result);
      }
      lmat_free(&solved);
    }
    lmat_free(&bartlett);
  }
  lmat_free(&factor);
  return status;
}
