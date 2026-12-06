/** @file rayleigh_quotient_iteration.h
 *  @brief Residual-stopped symmetric Rayleigh quotient iteration over fixed-shift inverse solves.
 */
#ifndef DATAMUNGE_ALGORITHMS_RAYLEIGH_QUOTIENT_ITERATION_H
#define DATAMUNGE_ALGORITHMS_RAYLEIGH_QUOTIENT_ITERATION_H

#include <datamunge/algorithms/inverse_iteration.h>

DATAMUNGE_C_BEGIN

/** @brief Step, convergence, input and retained-history policy. */
typedef struct datamunge_algorithms_RayleighOptions {
  size_t max_iterations;    /**< Maximum changing-shift solves. */
  double tolerance;         /**< Finite nonnegative relative residual threshold. */
  size_t max_order;         /**< Complete input order ceiling, or zero. */
  size_t max_trace_entries; /**< Online history ceiling when observing, or zero. */
} datamunge_algorithms_RayleighOptions;

/** @brief One actual initial or post-solve state. */
typedef struct datamunge_algorithms_RayleighStep {
  size_t             iteration; /**< Completed changing-shift solves. */
  double             shift;     /**< Solve shift, zero for the starting state. */
  datamunge_cvec_f64 vector;    /**< Actual normalized iterate, borrowed during the callback. */
  datamunge_algorithms_InverseDiagnostics diagnostics; /**< Matching quotient and residuals. */
  bool converged; /**< Whether the relative residual meets tolerance. */
} datamunge_algorithms_RayleighStep;

/** @brief Receive one actual Rayleigh iteration boundary.
 *  @param user Caller context.
 *  @param step Borrowed actual state.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_RayleighObserver)(
    void*                                    user,
    const datamunge_algorithms_RayleighStep* step);

/** @brief Owned final estimate and actual changing-shift work. */
typedef struct datamunge_algorithms_RayleighRun {
  double*                                 vector;      /**< Owned normalized final vector. */
  size_t                                  size;        /**< Number of vector entries. */
  datamunge_algorithms_InverseDiagnostics diagnostics; /**< Matching quotient and residuals. */
  bool                                    converged;   /**< Relative residual meets tolerance. */
  size_t                                  solves; /**< Actual completed changing-shift solves. */
  size_t                                  factorizations; /**< Actual complete factorizations. */
  size_t matrix_vector_products; /**< One initial product and two per solve. */
} datamunge_algorithms_RayleighRun;

/** @brief Refine a symmetric eigenpair with a changing Rayleigh shift and pre-solve residual
 * stopping.
 *  @param matrix Borrowed finite square matrix; roundoff-level asymmetry is averaged.
 *  @param start Borrowed finite nonzero start of matching order.
 *  @param options Convergence and size policies.
 *  @param observe Optional actual-state callback after each admitted boundary.
 *  @param user Observer context.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_DOMAIN_ERROR, DATAMUNGE_OVERFLOW, DATAMUNGE_NO_MEMORY or an observer error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rayleigh_iteration(
    datamunge_algorithms_IterativeMatrix  matrix,
    datamunge_cvec_f64                    start,
    datamunge_algorithms_RayleighOptions  options,
    datamunge_algorithms_RayleighObserver observe,
    void*                                 user,
    datamunge_algorithms_RayleighRun*     out);

/** @brief Release the owned vector and clear the result.
 *  @param out Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_RayleighRun_free(datamunge_algorithms_RayleighRun* out);

/** @brief Borrow the original rounded-basis three-by-three example for process lifetime.
 *  @return Read-only matrix of order three. */
DATAMUNGE_C_API datamunge_cmat_f64 datamunge_algorithms_rayleigh_example_matrix(void);

DATAMUNGE_C_END
#endif
