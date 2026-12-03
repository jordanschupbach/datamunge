/** @file linear_solvers.h
 *  @brief Biconjugate gradient (BiCG) for nonsymmetric systems, on a dense matrix or matrix-free.
 *
 *  Gaussian elimination, Gauss-Jordan, Gauss-Seidel and conjugate gradient have their own units;
 *  Thomas, Levinson and SOR have their own C headers.
 *
 *  C++: datamunge/algorithms/linear_solvers.hpp wraps this API (both biconjugate_gradient overloads).
 *
 *  Reference: Fletcher (1976), Conjugate gradient methods for indefinite systems, LNM 506,
 *  doi:10.1007/BFb0080116.
 */
#ifndef DATAMUNGE_ALGORITHMS_LINEAR_SOLVERS_H
#define DATAMUNGE_ALGORITHMS_LINEAR_SOLVERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result of a dense iterative solve. Release with datamunge_algorithms_IterativeSolution_free(). */
typedef struct datamunge_algorithms_IterativeSolution {
  bool converged;  /**< Whether the tolerance was reached. */
  double* x;       /**< Approximate solution (n entries; NULL when n is 0). */
  size_t x_size;   /**< n. */
  int iterations;  /**< Iterations performed. */
  double residual; /**< Final recursively updated residual norm. */
} datamunge_algorithms_IterativeSolution;

/** @brief Applies a linear operator: writes y = A x.
 *  @param user Caller context.
 *  @param x Input of n entries.
 *  @param n Length of x (the size of b).
 *  @param y Output buffer with room for n entries.
 *  @param y_size Receives the length of the produced vector; any value other than n (only the
 *                first n entries are written) is reported as DATAMUNGE_INVALID_ARGUMENT.
 *  @return DATAMUNGE_OK, or an error that stops the solve. */
typedef datamunge_status (*datamunge_algorithms_LinearOperator)(void* user, const double* x, size_t n, double* y,
                                                                 size_t* y_size);

/** @brief Result of the matrix-free solve. Release with datamunge_algorithms_BiCGResult_free(). */
typedef struct datamunge_algorithms_BiCGResult {
  double* x;                 /**< Final iterate (n entries). */
  size_t x_size;             /**< n. */
  bool converged;            /**< Whether the relative residual reached the tolerance. */
  bool breakdown;            /**< Whether a vanishing inner product or shadow residual stopped it. */
  int iterations;            /**< Iterations taken. */
  int products;              /**< Operator applications (two per iteration). */
  double* residual_history;  /**< ||r_k|| / ||b|| for k = 0 .. iterations. */
  size_t residual_count;     /**< Entries in residual_history. */
} datamunge_algorithms_BiCGResult;

/** @brief Releases a dense iterative result (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_IterativeSolution_free(datamunge_algorithms_IterativeSolution* s);
/** @brief Releases a matrix-free result (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_BiCGResult_free(datamunge_algorithms_BiCGResult* r);

/** @brief Dense BiCG from x0 = 0 with shadow residual b; stops when ||r|| < tol or on an inner
 *         product below 1e-30 in magnitude.
 *  @param rows n row pointers; row i holds widths[i] >= n entries (only the first n are used).
 *  @param widths Row lengths.
 *  @param n Rows.
 *  @param b Right-hand side.
 *  @param b_size Its length (must be n).
 *  @param max_iter Iteration cap.
 *  @param tol Absolute residual tolerance.
 *  @param out Receives the solution.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a short row or b_size != n, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_biconjugate_gradient(const double* const* rows,
                                                                          const size_t* widths, size_t n,
                                                                          const double* b, size_t b_size,
                                                                          int max_iter, double tol,
                                                                          datamunge_algorithms_IterativeSolution* out);

/** @brief Matrix-free BiCG from x0 = 0 with relative tolerance ||r|| <= tol ||b|| and scale-aware
 *         breakdown detection.
 *  @param apply A x.
 *  @param apply_transpose A^T x.
 *  @param user Passed to both operators.
 *  @param b Right-hand side.
 *  @param n Its length.
 *  @param max_iter Iteration cap.
 *  @param tol Relative tolerance.
 *  @param shadow Shadow residual, or NULL / shadow_size 0 for b.
 *  @param shadow_size Its length (0 or n).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a wrong shadow or operator-result size; an
 *          operator's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_biconjugate_gradient_operator(
    datamunge_algorithms_LinearOperator apply, datamunge_algorithms_LinearOperator apply_transpose, void* user,
    const double* b, size_t n, int max_iter, double tol, const double* shadow, size_t shadow_size,
    datamunge_algorithms_BiCGResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LINEAR_SOLVERS_H */
