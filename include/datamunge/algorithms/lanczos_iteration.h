/** @file lanczos_iteration.h
 *  @brief Dense symmetric Lanczos iteration with full reorthogonalization and stage capture.
 *
 *  Matrices are dense row-major n x n arrays (exactly symmetric, finite).
 *
 *  C++: datamunge/algorithms/lanczos_iteration.hpp wraps this API (datamunge::algorithms::
 *  lanczos_iteration, lanczos_trace).
 *
 *  Reference: C. Lanczos (1950), An iteration method for the solution of the eigenvalue problem
 *  of linear differential and integral operators, J. Res. Nat. Bur. Standards 45(4), 255-282.
 */
#ifndef DATAMUNGE_ALGORITHMS_LANCZOS_ITERATION_H
#define DATAMUNGE_ALGORITHMS_LANCZOS_ITERATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tridiagonal coefficients and basis. Release with datamunge_algorithms_LanczosResult_free(). */
typedef struct datamunge_algorithms_LanczosResult {
  double* alpha;      /**< Diagonal coefficients, one per basis vector. */
  size_t alpha_size;  /**< Number of alphas (= basis_count). */
  double* beta;       /**< Residual norms (first m - 1 steps). */
  size_t beta_size;   /**< Number of betas. */
  double* basis;      /**< basis_count x dimension normalized vectors, row-major. */
  size_t basis_count; /**< Number of basis vectors. */
  size_t dimension;   /**< n. */
} datamunge_algorithms_LanczosResult;

/** @brief Stopping reason. */
typedef enum datamunge_algorithms_LanczosStop {
  DATAMUNGE_ALGORITHMS_LANCZOS_STEP_LIMIT = 0,         /**< Requested step ceiling reached. */
  DATAMUNGE_ALGORITHMS_LANCZOS_INVARIANT_SUBSPACE = 1, /**< Residual norm below 1e-12. */
  DATAMUNGE_ALGORITHMS_LANCZOS_ZERO_START = 2,         /**< Zero start vector. */
  DATAMUNGE_ALGORITHMS_LANCZOS_EMPTY = 3,              /**< Empty matrix. */
  DATAMUNGE_ALGORITHMS_LANCZOS_DIMENSION_LIMIT = 4     /**< Full n-dimensional basis reached. */
} datamunge_algorithms_LanczosStop;

/** @brief Work counters. */
typedef struct datamunge_algorithms_LanczosWork {
  size_t matvecs;            /**< Dense matrix-vector products. */
  size_t matrix_products;    /**< Scalar matrix-entry products. */
  size_t dot_products;       /**< Inner products (excluding norms). */
  size_t reorth_projections; /**< Gram subtraction projections. */
  size_t norm_evaluations;   /**< Norm calls. */
} datamunge_algorithms_LanczosWork;

/** @brief One Gram projection. */
typedef struct datamunge_algorithms_LanczosProjection {
  size_t iteration;   /**< Current iteration. */
  size_t basis_index; /**< Basis vector projected out. */
  double coefficient; /**< Inner product used. */
} datamunge_algorithms_LanczosProjection;

/** @brief One iteration; its vectors are trace.step_vectors[index * 3n ...] (A v, three-term residual,
 *  reorthogonalized residual, n each). */
typedef struct datamunge_algorithms_LanczosStep {
  size_t iteration;     /**< Iteration. */
  double alpha;         /**< v . A v. */
  double beta_previous; /**< Previous residual norm. */
  double residual_norm; /**< Final residual norm. */
} datamunge_algorithms_LanczosStep;

/** @brief Complete run. Release with datamunge_algorithms_LanczosTrace_free(). */
typedef struct datamunge_algorithms_LanczosTrace {
  datamunge_algorithms_LanczosResult result;          /**< Coefficients and basis. */
  datamunge_algorithms_LanczosWork work;              /**< Work. */
  datamunge_algorithms_LanczosStop stop;              /**< Stopping reason. */
  double initial_norm;                                /**< Start-vector norm (zero if not computed). */
  datamunge_algorithms_LanczosStep* steps;            /**< Iterations. */
  size_t step_count;                                  /**< Number of iterations. */
  double* step_vectors;                               /**< step_count * 3n stage vectors. */
  datamunge_algorithms_LanczosProjection* projections; /**< Gram coefficients in order. */
  size_t projection_count;                            /**< Number of projections. */
  size_t captured_entries;                            /**< Logical scalar/stage/projection records. */
} datamunge_algorithms_LanczosTrace;

/** @brief Runs up to @p m Lanczos steps from start vector @p b.
 *  @param a Row-major n x n exactly symmetric finite matrix.
 *  @param n Matrix order.
 *  @param b Finite start vector.
 *  @param b_size Its length (must equal n).
 *  @param m Nonnegative step ceiling.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lanczos steps/shape", "Lanczos finite matrix",
 *          "Lanczos finite start", "Lanczos exact symmetry required"); DATAMUNGE_OVERFLOW ("Lanczos nonfinite
 *          arithmetic", "Lanczos norm range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_iteration(const double* a, size_t n, const double* b,
                                                                        size_t b_size, int m,
                                                                        datamunge_algorithms_LanczosResult* out);

/** @brief Lanczos with work counts, stage vectors and projections.
 *  @param a Row-major n x n matrix.
 *  @param n Matrix order.
 *  @param b Start vector.
 *  @param b_size Its length.
 *  @param m Step ceiling.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lanczos_iteration(), plus DATAMUNGE_LENGTH_ERROR ("Lanczos trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lanczos_trace(const double* a, size_t n, const double* b,
                                                                    size_t b_size, int m, size_t max_entries,
                                                                    datamunge_algorithms_LanczosTrace* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_LanczosResult_free(datamunge_algorithms_LanczosResult* result);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LanczosTrace_free(datamunge_algorithms_LanczosTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LANCZOS_ITERATION_H */
