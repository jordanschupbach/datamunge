/** @file simplex.h
 *  @brief Bounded primal tableau simplex for max c.x subject to A x <= b, x >= 0, b >= 0.
 *
 *  Starts from the feasible slack basis, enters the smallest-index improving column (Bland) and
 *  breaks ratio ties by the smaller basic variable index.
 *
 *  C++: datamunge/algorithms/simplex.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIMPLEX_H
#define DATAMUNGE_ALGORITHMS_SIMPLEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping condition (same values as C++ SimplexStatus). */
typedef enum datamunge_algorithms_SimplexStatus {
  DATAMUNGE_ALGORITHMS_SIMPLEX_OPTIMAL = 0,        /**< No reduced cost below -tolerance. */
  DATAMUNGE_ALGORITHMS_SIMPLEX_UNBOUNDED = 1,      /**< Improving column has no positive pivot. */
  DATAMUNGE_ALGORITHMS_SIMPLEX_ITERATION_LIMIT = 2 /**< max_pivots reached with an improving column. */
} datamunge_algorithms_SimplexStatus;

/** @brief Tolerance and size/work/history policies. */
typedef struct datamunge_algorithms_SimplexOptions {
  double tolerance;          /**< Finite positive threshold (default 1e-9). */
  size_t max_pivots;         /**< Pivot limit; zero allows only the initial check (default 100000). */
  size_t max_cells;          /**< Tableau cells; zero disables (default 1000000). */
  size_t max_history_values; /**< Captured cells plus basis entries; zero disables (default 1000000). */
} datamunge_algorithms_SimplexOptions;

/** @brief One pivot; its basis and tableau are the matching rows of the run's history arrays. */
typedef struct datamunge_algorithms_SimplexPivot {
  size_t entering; /**< Entering variable. */
  size_t leaving;  /**< Leaving basic variable. */
  size_t row;      /**< Pivot row. */
  double pivot;    /**< Pre-normalization pivot coefficient. */
} datamunge_algorithms_SimplexPivot;

/** @brief Result, work and optional history. Release with datamunge_algorithms_SimplexRun_free(). */
typedef struct datamunge_algorithms_SimplexRun {
  datamunge_algorithms_SimplexStatus status; /**< Stopping condition. */
  double value;                              /**< Objective (zero when unbounded). */
  double* x;                                 /**< Structural values (NULL when unbounded). */
  size_t x_size;                             /**< n, or zero when unbounded. */
  size_t pivots;                             /**< Executed pivots. */
  size_t cell_updates;                       /**< Row divisions plus elimination subtractions. */
  datamunge_algorithms_SimplexPivot* history; /**< Post-pivot records (trace only), else NULL. */
  size_t history_size;                       /**< Number of records. */
  size_t* history_basis;                     /**< history_size rows of m basis entries. */
  double* history_tableaux;                  /**< history_size row-major (m+1) x (n+m+1) tableaux. */
  size_t rows;                               /**< m. */
  size_t width;                              /**< n + m + 1 tableau columns. */
} datamunge_algorithms_SimplexRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SimplexOptions datamunge_algorithms_SimplexOptions_default(void) {
  datamunge_algorithms_SimplexOptions o;
  o.tolerance = 1e-9;
  o.max_pivots = 100000;
  o.max_cells = 1000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Maximizes c.x subject to A x <= b, x >= 0.
 *  @param c Objective (n).
 *  @param n Variables.
 *  @param A Row-major m x n constraints.
 *  @param b Right-hand sides (m, finite and nonnegative).
 *  @param m Constraints.
 *  @param options Policies.
 *  @param capture Nonzero to record post-pivot states.
 *  @param out Receives the run; release with datamunge_algorithms_SimplexRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simplex: shape/tolerance", "simplex: objective",
 *          "simplex: constraint shape/rhs", "simplex: coefficient"); DATAMUNGE_DOMAIN_ERROR ("simplex:
 *          nonfinite arithmetic"); DATAMUNGE_LENGTH_ERROR for capacities and policies; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_simplex_run(const double* c, size_t n, const double* A,
                                                                  const double* b, size_t m,
                                                                  datamunge_algorithms_SimplexOptions options, int capture,
                                                                  datamunge_algorithms_SimplexRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SimplexRun_free(datamunge_algorithms_SimplexRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIMPLEX_H */
