/** @file least_squares.h
 *  @brief Dense linear least squares (normal equations, Householder QR or SVD) and the
 *         conditioning helpers around it.
 *
 *  For the suffixes f64, f32 and ld, built on decompositions.h with the loop order of the C++
 *  templates in least_squares.hpp (identical results):
 *
 *  - `gram_S(X, G)`: G = X^T X (p x p), accumulated row by row over the upper triangle.
 *  - `least_squares_S(X, y, method, coefficients, residuals, &residual_norm, &rank)`: minimizes
 *    ||y - X b|| for n x p X with n >= p; coefficients has p elements, residuals n.
 *    DATAMUNGE_RUNTIME_ERROR when Cholesky of X^T X breaks down (normal equations) or X is
 *    rank-deficient (QR); the SVD method returns the minimum-norm solution and the numerical rank.
 *  - `relative_error_S(x, n, reference, m, &e)`: ||x - reference|| / ||reference||.
 *  - `backward_error_S(A, x, nx, b, nb, &e)`: ||b - A x|| / (||A||_F ||x|| + ||b||).
 *  - `vandermonde_S(x, n, degree, V)`: V(i, j) = x_i^j (n x (degree + 1)).
 *  - `equilibrate_columns_S(X)`: scales each nonzero column to unit 2-norm, in place.
 *  - `standardize_columns_S(X)`: centers and scales each column to unit sample standard
 *    deviation (constant columns become 0), in place.
 *  - `correlation_matrix_S(X, R)`: the p x p sample correlation matrix.
 *
 *  `least_squares_accuracy(X, y, n, reference, &accuracy)` compares the three methods on double
 *  data against a long double SVD reference solution (written to reference, p elements).
 *
 *  C++: datamunge/linalg/least_squares.hpp.
 */
#ifndef DATAMUNGE_LINALG_LEAST_SQUARES_H
#define DATAMUNGE_LINALG_LEAST_SQUARES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Least squares algorithm (values match datamunge::linalg::LeastSquaresMethod). */
typedef enum datamunge_linalg_LeastSquaresMethod {
  DATAMUNGE_LINALG_LEAST_SQUARES_NORMAL_EQUATIONS = 0, /**< Cholesky of X^T X. */
  DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR = 1,   /**< Householder QR of X. */
  DATAMUNGE_LINALG_LEAST_SQUARES_SVD = 2               /**< One-sided Jacobi SVD (minimum-norm). */
} datamunge_linalg_LeastSquaresMethod;

/** @brief Human-readable method name ("normal equations", "Householder QR", "SVD", "?"). */
DATAMUNGE_C_API const char* datamunge_linalg_least_squares_method_name(datamunge_linalg_LeastSquaresMethod method);

/** @brief Accuracy report of datamunge_linalg_least_squares_accuracy. */
typedef struct datamunge_linalg_LeastSquaresAccuracy {
  double condition_number;              /**< kappa_2(X). */
  double equilibrated_condition_number; /**< kappa_2 of X with unit-norm columns. */
  double tan_theta;                     /**< ||r|| / ||X b||. */
  double normal_equations_error;        /**< Relative error of the normal equations (NaN on breakdown). */
  double qr_error;                      /**< Relative error of Householder QR (NaN if rank-deficient). */
  double svd_error;                     /**< Relative error of the SVD. */
} datamunge_linalg_LeastSquaresAccuracy;

/** @brief Compares the three methods against a long double reference (see the file comment).
 *  @param X n x p data matrix (n >= p).
 *  @param y Response of length n.
 *  @param n Length of y (must equal X.rows).
 *  @param reference Receives the p reference coefficients.
 *  @param accuracy Receives the report.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_least_squares_accuracy(datamunge_cmat_f64 X, const double* y, size_t n,
                                                                         double* reference,
                                                                         datamunge_linalg_LeastSquaresAccuracy* accuracy);

/* clang-format off */
/** @brief Declares the least squares routines for floating type T with suffix S (see the file comment). */
#define DATAMUNGE_LINALG_DECLARE_LEAST_SQUARES(T, S)                                                             \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_gram_##S(datamunge_cmat_##S X, datamunge_mat_##S G);         \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_least_squares_##S(                                           \
      datamunge_cmat_##S X, datamunge_cvec_##S y, datamunge_linalg_LeastSquaresMethod method, T* coefficients,   \
      T* residuals, T* residual_norm, size_t* rank);                                                             \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_relative_error_##S(const T* x, size_t n, const T* reference, \
                                                                       size_t m, T* error);                      \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_backward_error_##S(datamunge_cmat_##S A, const T* x,         \
                                                                       size_t nx, const T* b, size_t nb,         \
                                                                       T* error);                                \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_vandermonde_##S(const T* x, size_t n, size_t degree,         \
                                                                    datamunge_mat_##S V);                        \
  DATAMUNGE_C_API void datamunge_linalg_equilibrate_columns_##S(datamunge_mat_##S X);                            \
  DATAMUNGE_C_API void datamunge_linalg_standardize_columns_##S(datamunge_mat_##S X);                            \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_correlation_matrix_##S(datamunge_cmat_##S X,                 \
                                                                           datamunge_mat_##S R);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_LEAST_SQUARES(double, f64)
DATAMUNGE_LINALG_DECLARE_LEAST_SQUARES(float, f32)
DATAMUNGE_LINALG_DECLARE_LEAST_SQUARES(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_LEAST_SQUARES_H */
