/** @file lanczos_analysis.h
 *  @brief Ritz-vector, full-residual, Gram and projection diagnostics of a Lanczos result, and
 *         the 30 x 30 symmetric study fixture.
 *
 *  The tridiagonal T (alpha on the diagonal, the first m - 1 betas off it) is diagonalised with
 *  cyclic Jacobi (tol 1e-13, 100 sweeps); Ritz vectors, residuals and errors are accumulated in
 *  long double.
 *
 *  C++: datamunge/algorithms/lanczos_analysis.hpp wraps this API.
 *
 *  Reference: B. N. Parlett (1998), The Symmetric Eigenvalue Problem, chapter 13.
 */
#ifndef DATAMUNGE_ALGORITHMS_LANCZOS_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_LANCZOS_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Ritz diagnostics (arrays library-allocated; release with datamunge_algorithms_LanczosRitzAnalysis_free()). */
typedef struct datamunge_algorithms_LanczosRitzAnalysis {
  size_t modes;                         /**< m, the number of Lanczos vectors (0 gives empty arrays). */
  size_t dimension;                     /**< n, the matrix order. */
  double* tridiagonal;                  /**< T, m x m row-major. */
  double* values;                       /**< Jacobi eigenvalues of T, descending (m). */
  double* coefficients;                 /**< Eigenvectors of T, m x m row-major, modes as columns. */
  double* vectors;                      /**< Ritz vectors, m x n row-major (one row per mode). */
  long double* vector_norms;            /**< Euclidean norms of the Ritz vectors (m). */
  long double* residual_norms;          /**< Norms of A y - theta y (m). */
  long double orthogonality_error;      /**< max |V^T V - I|. */
  long double projection_error;         /**< max |V^T A V - T|. */
  long double projected_eigen_residual; /**< max over modes of |T q - theta q|. */
} datamunge_algorithms_LanczosRitzAnalysis;

/** @brief Releases the arrays of @p analysis (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_LanczosRitzAnalysis_free(datamunge_algorithms_LanczosRitzAnalysis* analysis);

/** @brief The 30 x 30 symmetric fixture with entries in [-1, 1) from a fixed LCG.
 *  @param out Receives 900 doubles, row-major. */
DATAMUNGE_C_API void datamunge_algorithms_lanczos_demo_matrix(double out[900]);

/** @brief Ritz diagnostics of a Lanczos result against the symmetric matrix it came from.
 *  @param a_rows Matrix rows (n pointers).
 *  @param a_sizes Row lengths (each must be n).
 *  @param n Matrix order.
 *  @param v_rows Basis vectors (nv pointers; nv must equal m).
 *  @param v_sizes Basis lengths (each must be n).
 *  @param nv Number of basis vectors.
 *  @param alpha Diagonal coefficients (m <= n).
 *  @param m Number of alphas.
 *  @param beta Off-diagonal coefficients (at least m - 1).
 *  @param nbeta Number of betas.
 *  @param max_modes Mode ceiling (0 = none).
 *  @param out Receives the diagnostics.
 *  @return DATAMUNGE_INVALID_ARGUMENT for shapes, non-finite or asymmetric input or a zero Ritz vector,
 *          DATAMUNGE_LENGTH_ERROR for the mode quota or geometry, DATAMUNGE_OVERFLOW for non-finite
 *          diagnostics, DATAMUNGE_RUNTIME_ERROR when the projected eigensystem residual is too large,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_ritz_analysis(
    const double* const* a_rows, const size_t* a_sizes, size_t n, const double* const* v_rows,
    const size_t* v_sizes, size_t nv, const double* alpha, size_t m, const double* beta, size_t nbeta,
    size_t max_modes, datamunge_algorithms_LanczosRitzAnalysis* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LANCZOS_ANALYSIS_H */
