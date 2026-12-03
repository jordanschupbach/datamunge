/** @file sor.h
 *  @brief Checked successive over-relaxation (SOR) sweeps from a zero iterate, with
 *         independently recomputed residuals, work counters and optional sweep histories.
 *
 *  A is given as n row pointers with their widths so that a ragged row reports "SOR:
 *  shape/RHS" at the row where it occurs. Every coordinate forms a Gauss-Seidel candidate in
 *  long double and blends (1-omega)*old+omega*candidate; residuals are long double hypot
 *  accumulations of A*x-b. Stopping is residual <= tolerance (checked before the first sweep).
 *
 *  C++: datamunge/algorithms/sor.hpp wraps this API.
 *
 *  Reference: D. M. Young (1954), Iterative methods for solving partial difference equations
 *  of elliptic type, Trans. AMS 76, doi:10.1090/S0002-9947-1954-0059635-7.
 */
#ifndef DATAMUNGE_ALGORITHMS_SOR_H
#define DATAMUNGE_ALGORITHMS_SOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Relaxation, stopping and work/capture policies. */
typedef struct datamunge_algorithms_SOROptions {
  double omega;                  /**< Finite relaxation factor in (0, 2); default 1. */
  int max_iterations;            /**< Nonnegative complete-sweep cap; default 1000. */
  double tolerance;              /**< Finite nonnegative absolute residual threshold; default 1e-10. */
  size_t max_cells;              /**< Cap on n*n; 0 disables; default 1000000. */
  size_t max_coefficient_visits; /**< Cap on update plus residual products; 0 disables; default 200000000. */
  size_t max_history_values;     /**< Cap on captured sweeps*(n+1); 0 disables; default 1000000. */
} datamunge_algorithms_SOROptions;

/** @brief The default options (omega 1, 1000 sweeps, tolerance 1e-10, the default caps).
 *  @return The defaults. */
DATAMUNGE_C_API datamunge_algorithms_SOROptions datamunge_algorithms_SOROptions_default(void);

/** @brief Library-owned SOR result. Release with datamunge_algorithms_SORRun_free(). */
typedef struct datamunge_algorithms_SORRun {
  double* x;                  /**< Final iterate (n values; NULL when n is 0). */
  size_t n;                   /**< Unknown count. */
  bool converged;             /**< Whether residual <= tolerance was reached. */
  int iterations;             /**< Completed sweeps. */
  double residual;            /**< Final recomputed ||A*x-b||. */
  double initial_residual;    /**< Residual at the zero iterate. */
  size_t coordinate_updates;  /**< Relaxed coordinate assignments. */
  size_t off_diagonal_visits; /**< A_ij*x_j terms in coordinate updates. */
  size_t residual_products;   /**< A_ij*x_j terms in residual recomputations. */
  size_t sweep_count;         /**< Captured sweeps (0 unless traced). */
  int* sweep_iterations;      /**< One-based sweep number of each captured sweep. */
  double* sweep_residuals;    /**< Residual after each captured sweep. */
  double* sweep_x;            /**< Row-major sweep_count x n iterates after each captured sweep. */
} datamunge_algorithms_SORRun;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_SORRun_free(datamunge_algorithms_SORRun* r);

/** @brief Solves A x = b by forward SOR sweeps from x = 0.
 *  @param rows n row pointers of A (may be NULL when n is 0).
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param b Right-hand side.
 *  @param b_size Length of b (must equal n).
 *  @param options Controls and policies.
 *  @param capture Whether to record every completed sweep.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SOR: shape/controls", "SOR: shape/RHS",
 *          "SOR: finite matrix", "SOR: diagonal"); DATAMUNGE_LENGTH_ERROR ("SOR: cells capacity",
 *          "SOR: matrix policy", "SOR: coefficient visits", "SOR: update capacity", "SOR: history
 *          capacity", "SOR: history"); DATAMUNGE_OVERFLOW ("SOR: arithmetic range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sor_run(const double* const* rows, const size_t* widths,
                                                              size_t n, const double* b, size_t b_size,
                                                              const datamunge_algorithms_SOROptions* options,
                                                              bool capture, datamunge_algorithms_SORRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SOR_H */
