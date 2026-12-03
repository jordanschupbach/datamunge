/** @file solvers.h
 *  @brief Krylov solvers for A x = b with A given as a callback: CG, preconditioned CG, MINRES,
 *         restarted GMRES and BiCGSTAB.
 *
 *  Each solver exists for the suffixes f64, f32 and ld and follows the C++ templates of
 *  solvers.hpp step for step, so both give identical iterates. The operator callback computes
 *  y = A x for vectors of length n; the PCG preconditioner callback computes z = M^-1 r with
 *  the same signature. A callback that returns a status other than DATAMUNGE_OK stops the solver,
 *  which returns that status unchanged.
 *
 *  x holds the initial guess on entry and the iterate on return (also when the iteration limit
 *  is reached; check result->converged). When ||b|| is 0, x is set to zero and the solve
 *  converges in 0 iterations. opts.max_iter of 0 means n; opts.tol is the relative residual
 *  ||r|| / ||b|| at which to stop.
 *
 *  C++: datamunge/linalg/solvers.hpp (cg, pcg, minres, gmres, bicgstab call these).
 */
#ifndef DATAMUNGE_LINALG_SOLVERS_H
#define DATAMUNGE_LINALG_SOLVERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping rule shared by the solvers. */
typedef struct datamunge_linalg_SolverOptions {
  double tol;      /**< Relative residual tolerance (1e-8 in C++). */
  size_t max_iter; /**< Iteration limit; 0 means the system dimension. */
} datamunge_linalg_SolverOptions;

/* clang-format off */
/** @brief Declares the solvers for floating element type T with suffix S.
 *
 *  - `datamunge_linalg_LinearOperator_S`: callback computing y = A x (x, y of length n).
 *  - `datamunge_linalg_SolverResult_S`: iterations, final relative residual, converged flag.
 *  - `cg_S(A, a_data, b, n, x, opts, &result)`: conjugate gradients (A symmetric positive definite).
 *  - `pcg_S(A, a_data, M, m_data, b, n, x, opts, &result)`: preconditioned CG.
 *  - `minres_S(...)`: MINRES (A symmetric, possibly indefinite).
 *  - `gmres_S(A, a_data, b, n, x, opts, restart, &result)`: GMRES(restart); restart 0 means no
 *    restarts (one cycle of up to max_iter steps).
 *  - `bicgstab_S(...)`: BiCGSTAB (general nonsymmetric A). */
#define DATAMUNGE_LINALG_DECLARE_SOLVERS(T, S)                                                               \
  typedef datamunge_status (*datamunge_linalg_LinearOperator_##S)(const T* x, T* y, size_t n, void* userdata); \
  typedef struct datamunge_linalg_SolverResult_##S {                                                          \
    size_t iterations; /**< Iterations performed. */                                                          \
    T residual_norm;   /**< Final ||r|| / ||b||. */                                                           \
    int converged;     /**< Nonzero when residual_norm <= tol. */                                             \
  } datamunge_linalg_SolverResult_##S;                                                                        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_cg_##S(                                                   \
      datamunge_linalg_LinearOperator_##S A, void* a_data, const T* b, size_t n, T* x,                       \
      datamunge_linalg_SolverOptions opts, datamunge_linalg_SolverResult_##S* result);                        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_pcg_##S(                                                  \
      datamunge_linalg_LinearOperator_##S A, void* a_data, datamunge_linalg_LinearOperator_##S M,             \
      void* m_data, const T* b, size_t n, T* x, datamunge_linalg_SolverOptions opts,                          \
      datamunge_linalg_SolverResult_##S* result);                                                             \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_minres_##S(                                               \
      datamunge_linalg_LinearOperator_##S A, void* a_data, const T* b, size_t n, T* x,                       \
      datamunge_linalg_SolverOptions opts, datamunge_linalg_SolverResult_##S* result);                        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_gmres_##S(                                                \
      datamunge_linalg_LinearOperator_##S A, void* a_data, const T* b, size_t n, T* x,                       \
      datamunge_linalg_SolverOptions opts, size_t restart, datamunge_linalg_SolverResult_##S* result);        \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_bicgstab_##S(                                             \
      datamunge_linalg_LinearOperator_##S A, void* a_data, const T* b, size_t n, T* x,                       \
      datamunge_linalg_SolverOptions opts, datamunge_linalg_SolverResult_##S* result);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_SOLVERS(double, f64)
DATAMUNGE_LINALG_DECLARE_SOLVERS(float, f32)
DATAMUNGE_LINALG_DECLARE_SOLVERS(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_SOLVERS_H */
