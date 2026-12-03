/** @file pde_solvers.h
 *  @brief Second-order finite differences for the Dirichlet Poisson problem -u'' = f on (0, 1),
 *         u(0) = alpha, u(1) = beta, on n uniform interior points, solved by the Thomas
 *         algorithm (thomas.h).
 *
 *  The tridiagonal system has diagonal 2/h^2 and off-diagonals -1/h^2 with h = 1/(n + 1); the
 *  boundary values are eliminated into the first and last right-hand-side entries (both into
 *  the single entry when n is 1, left first). Residuals are accumulated in long double and
 *  rounded once.
 *
 *  C++: datamunge/algorithms/pde_solvers.hpp (finite_difference_poisson,
 *  finite_difference_poisson_solve) wraps this API.
 *
 *  Reference: LeVeque (2007), Finite Difference Methods for Ordinary and Partial Differential
 *  Equations, SIAM, Chapter 2.
 */
#ifndef DATAMUNGE_ALGORITHMS_PDE_SOLVERS_H
#define DATAMUNGE_ALGORITHMS_PDE_SOLVERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Source callback: writes f(x) to @p out and returns DATAMUNGE_OK, or a failure status
 *         that aborts the solve unchanged. */
typedef datamunge_status (*datamunge_algorithms_poisson_source_fn)(void* user, double x, double* out);

/** @brief Solution and optional diagnostics. Release with datamunge_algorithms_PoissonResult_free(). */
typedef struct datamunge_algorithms_PoissonResult {
  size_t n;                /**< Interior points. */
  double* u;               /**< n + 2 solved values including both boundaries. */
  double h;                /**< Spacing 1/(n + 1) (diagnostics). */
  double diagonal;         /**< 2/h^2 (diagnostics). */
  double off_diagonal;     /**< -1/h^2 (diagnostics). */
  double* x;               /**< n + 2 coordinates (diagnostics; else NULL). */
  double* source;          /**< n callback samples (diagnostics; else NULL). */
  double* rhs;             /**< n samples with the boundary terms added (diagnostics; else NULL). */
  double* residual;        /**< n rounded discrete residuals (diagnostics; else NULL). */
  double max_abs_residual; /**< Largest |residual| (diagnostics). */
} datamunge_algorithms_PoissonResult;

/** @brief Releases a result and zeroes it (NULL is ignored). @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_PoissonResult_free(datamunge_algorithms_PoissonResult* r);

/** @brief Assembles and solves the uniform Poisson problem.
 *  @param f Source callback, invoked exactly n times on success (in increasing x).
 *  @param user Callback context.
 *  @param alpha Finite left boundary value.  @param beta Finite right boundary value.
 *  @param n Positive interior count with n + 2 representable as int.
 *  @param diagnostics Also fill h, the diagonals, x, source, rhs and residuals.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Poisson requires positive n, a source and
 *          finite boundaries", "Poisson source sample is nonfinite"); DATAMUNGE_LENGTH_ERROR
 *          ("Poisson signed grid count overflow"); DATAMUNGE_OVERFLOW ("Poisson arithmetic is
 *          nonfinite", "Poisson residual does not fit double"); a datamunge_algorithms_thomas_run()
 *          status; the callback's status; or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_finite_difference_poisson(
    datamunge_algorithms_poisson_source_fn f, void* user, double alpha, double beta, int n, bool diagnostics,
    datamunge_algorithms_PoissonResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PDE_SOLVERS_H */
