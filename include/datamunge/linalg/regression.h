/** @file regression.h
 *  @brief Ordinary least squares with inference: dense (Householder QR) and sparse (CG or
 *         Jacobi-preconditioned CG on the normal equations).
 *
 *  Literal ports of the C++ templates in regression.hpp (identical results). The caller provides
 *  every output: coefficients, parameter_variances and standard_errors of p elements; fitted and
 *  residuals of n; the p x p covariance view. Inputs need n == y.size and n > p, otherwise
 *  DATAMUNGE_INVALID_ARGUMENT ("<fn>: X.rows() must equal y.size()", ...). A rank-deficient
 *  design, an unconverged solve or a non positive definite X^T X give DATAMUNGE_RUNTIME_ERROR
 *  with the C++ message.
 *
 *  - `linear_regression_S(X, y, coefficients, fitted, residuals, covariance, variances,
 *    standard_errors, &summary)` for S = f64, f32, ld.
 *  - `sparse_linear_regression_S(X, y, n, solver, use_jacobi, ...)` for S = f64, f32; X is a
 *    compressed COO view (see sparse.h).
 *
 *  C++: datamunge/linalg/regression.hpp.
 */
#ifndef DATAMUNGE_LINALG_REGRESSION_H
#define DATAMUNGE_LINALG_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/solvers.h>
#include <datamunge/linalg/sparse.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* clang-format off */
/** @brief Declares the summary struct and dense regression for floating type T with suffix S. */
#define DATAMUNGE_LINALG_DECLARE_REGRESSION(T, S)                                                                 \
  /** @brief Goodness-of-fit summary of a regression. */                                                         \
  typedef struct datamunge_linalg_RegressionSummary_##S {                                                         \
    T residual_sum_of_squares;  /**< RSS. */                                                                      \
    T explained_sum_of_squares; /**< ESS around the mean of y. */                                                 \
    T total_sum_of_squares;     /**< TSS around the mean of y. */                                                 \
    T sigma2;                   /**< RSS / (n - p). */                                                            \
    T sigma;                    /**< sqrt(sigma2). */                                                             \
    T r_squared;                /**< 1 - RSS / TSS (1 or 0 when TSS is 0). */                                     \
    T adjusted_r_squared;       /**< 1 - (1 - R^2)(n - 1)/(n - p). */                                             \
    size_t observations;        /**< n. */                                                                        \
    size_t predictors;          /**< p. */                                                                        \
    size_t degrees_of_freedom;  /**< n - p. */                                                                    \
  } datamunge_linalg_RegressionSummary_##S;                                                                       \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_linear_regression_##S(                                        \
      datamunge_cmat_##S X, datamunge_cvec_##S y, T* coefficients, T* fitted, T* residuals,                       \
      datamunge_mat_##S covariance, T* parameter_variances, T* standard_errors,                                   \
      datamunge_linalg_RegressionSummary_##S* summary);

/** @brief Declares the sparse regression for floating type T with suffix S. */
#define DATAMUNGE_LINALG_DECLARE_SPARSE_REGRESSION(T, S)                                                          \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_sparse_linear_regression_##S(                                 \
      datamunge_linalg_SparseCOO_##S X, const T* y, size_t n, datamunge_linalg_SolverOptions solver,              \
      int use_jacobi, T* coefficients, T* fitted, T* residuals, datamunge_mat_##S covariance,                     \
      T* parameter_variances, T* standard_errors, datamunge_linalg_RegressionSummary_##S* summary);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_REGRESSION(double, f64)
DATAMUNGE_LINALG_DECLARE_REGRESSION(float, f32)
DATAMUNGE_LINALG_DECLARE_REGRESSION(long double, ld)
DATAMUNGE_LINALG_DECLARE_SPARSE_REGRESSION(double, f64)
DATAMUNGE_LINALG_DECLARE_SPARSE_REGRESSION(float, f32)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_REGRESSION_H */
