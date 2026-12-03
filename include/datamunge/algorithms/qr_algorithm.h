/** @file qr_algorithm.h
 *  @brief Checked dense symmetric shifted (Wilkinson) Householder QR eigenvalue iteration with
 *         deflation histories.
 *
 *  Input matrices are row pointers with per-row widths (ragged input is reported as in C++);
 *  output matrices are row-major n x n arrays.
 *
 *  C++: datamunge/algorithms/qr_algorithm.hpp wraps this API (datamunge::algorithms::
 *  qr_eigenvalues_run, qr_eigenvalues_trace, qr_eigenvalues, qr_tridiagonal).
 *
 *  Reference: Francis (1961), The QR Transformation, Part I, doi:10.1093/comjnl/4.3.265.
 */
#ifndef DATAMUNGE_ALGORITHMS_QR_ALGORITHM_H
#define DATAMUNGE_ALGORITHMS_QR_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Solver and history policies (C++ defaults: 256, 1000, 1e-12, 1000000). */
typedef struct datamunge_algorithms_QrOptions {
  size_t max_order;         /**< Largest matrix order; zero disables. */
  size_t max_iterations;    /**< Maximum QR steps per active block. */
  double tolerance;         /**< Positive finite relative deflation tolerance. */
  size_t max_trace_entries; /**< n*n + 1 per record; zero disables. */
} datamunge_algorithms_QrOptions;

/** @brief One QR step or pre-step deflation; its matrix is trace->step_matrices[k*n*n ..]. */
typedef struct datamunge_algorithms_QrStep {
  size_t active;        /**< Active block order. */
  size_t iteration;     /**< QR steps on this block (0 for an initial deflation). */
  double shift;         /**< Wilkinson shift (0 before any step). */
  double trailing_norm; /**< Euclidean norm of the trailing row's off-diagonal part. */
  bool deflated;        /**< Whether the trailing row passed the tolerance. */
} datamunge_algorithms_QrStep;

/** @brief Spectrum, final matrix and optional history. Release with datamunge_algorithms_QrResult_free(). */
typedef struct datamunge_algorithms_QrResult {
  double* eigenvalues;                 /**< n ascending values. */
  size_t n;                            /**< Matrix order. */
  double* matrix;                      /**< Final n x n matrix. */
  datamunge_algorithms_QrStep* steps;  /**< Records (trace only). */
  size_t step_count;                   /**< Number of records. */
  double* step_matrices;               /**< n*n entries per record. */
  size_t iterations;                   /**< Total QR steps. */
  size_t deflations;                   /**< Accepted eigenvalues. */
} datamunge_algorithms_QrResult;

/** @brief Symmetric eigenvalues by dense shifted Householder QR.
 *  @param rows Row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows (the order).
 *  @param options Policies.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("qr_eigenvalues: tolerance must be finite and
 *          positive", "qr_eigenvalues: nonsquare input", "qr_eigenvalues: nonfinite input",
 *          "qr_eigenvalues: nonsymmetric input"); DATAMUNGE_LENGTH_ERROR ("qr_eigenvalues: order
 *          policy"); DATAMUNGE_RUNTIME_ERROR ("qr_eigenvalues: no convergence within block budget");
 *          DATAMUNGE_OVERFLOW ("qr_eigenvalues: nonfinite arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qr_eigenvalues_run(const double* const* rows,
                                                                         const size_t* widths, size_t n,
                                                                         const datamunge_algorithms_QrOptions* options,
                                                                         datamunge_algorithms_QrResult* out);

/** @brief As datamunge_algorithms_qr_eigenvalues_run(), recording every step and deflation.
 *  @param rows Row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param options Policies.
 *  @param out Receives the result (zeroed on failure).
 *  @return As qr_eigenvalues_run, plus DATAMUNGE_LENGTH_ERROR ("qr_eigenvalues: history policy",
 *          "qr_eigenvalues: history size overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qr_eigenvalues_trace(
    const double* const* rows, const size_t* widths, size_t n, const datamunge_algorithms_QrOptions* options,
    datamunge_algorithms_QrResult* out);

/** @brief Ascending eigenvalues with the default order policy.
 *  @param rows Row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param max_iter Nonnegative per-block step budget.
 *  @param tol Positive finite relative tolerance.
 *  @param eigenvalues Caller buffer of @p n entries.
 *  @return As qr_eigenvalues_run, plus DATAMUNGE_INVALID_ARGUMENT ("qr_eigenvalues: negative
 *          iteration budget"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qr_eigenvalues(const double* const* rows, const size_t* widths,
                                                                     size_t n, int max_iter, double tol,
                                                                     double* eigenvalues);

/** @brief Symmetric tridiagonal Toeplitz matrix (diagonal d, off-diagonal e).
 *  @param n Order.
 *  @param diagonal Finite diagonal value.
 *  @param off_diagonal Finite off-diagonal value.
 *  @param max_order Order policy; zero disables.
 *  @param out Receives the library-allocated row-major n x n matrix (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("qr_tridiagonal: nonfinite coefficient");
 *          DATAMUNGE_LENGTH_ERROR ("qr_tridiagonal: order policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qr_tridiagonal(size_t n, double diagonal, double off_diagonal,
                                                                     size_t max_order, double** out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_QrResult_free(datamunge_algorithms_QrResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QR_ALGORITHM_H */
