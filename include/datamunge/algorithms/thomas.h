/** @file thomas.h
 *  @brief Thomas algorithm for tridiagonal systems: no-pivot forward elimination and back
 *         substitution with finite-arithmetic checks, the residual b - A x, work counters, an
 *         optional sweep record and a 1-D Poisson example system.
 *
 *  Row i of the system is sub[i] x[i-1] + diag[i] x[i] + super[i] x[i+1] = rhs[i]; sub[0] and
 *  super[n-1] are ignored.
 *
 *  C++: datamunge/algorithms/thomas.hpp wraps this API (datamunge::algorithms::thomas_run,
 *  thomas_trace, thomas_solve, thomas_poisson_example).
 *
 *  Reference: L. H. Thomas (1949), Elliptic Problems in Linear Difference Equations over a
 *  Network, Watson Sci. Comput. Lab. Report, Columbia University.
 */
#ifndef DATAMUNGE_ALGORITHMS_THOMAS_H
#define DATAMUNGE_ALGORITHMS_THOMAS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Geometry and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_ThomasOptions {
  size_t max_rows;    /**< Rows (default 1000000). */
  size_t max_records; /**< Forward plus backward records (default 1000000). */
} datamunge_algorithms_ThomasOptions;

/** @brief One sweep record. */
typedef struct datamunge_algorithms_ThomasStep {
  bool backward;     /**< Back substitution rather than elimination. */
  size_t row;        /**< Row updated. */
  double multiplier; /**< Forward multiplier (0 backward). */
  double pivot;      /**< Eliminated diagonal / back-substitution divisor. */
  double rhs;        /**< Transformed right-hand side. */
  double value;      /**< Computed x (0 forward). */
} datamunge_algorithms_ThomasStep;

/** @brief Solution, eliminated system, residual, counters and history.
 *         Release with datamunge_algorithms_ThomasRun_free(). */
typedef struct datamunge_algorithms_ThomasRun {
  double* x;            /**< Solution (n values; NULL when n is 0). */
  double* diagonal;     /**< Eliminated diagonal. */
  double* rhs;          /**< Transformed right-hand side. */
  double* residual;     /**< b - A x with the original diagonals. */
  size_t n;             /**< Rows. */
  double residual_norm; /**< Euclidean norm accumulated by hypot. */
  size_t eliminations;  /**< Forward updates. */
  size_t substitutions; /**< Back substitutions. */
  size_t divisions;     /**< Divisions. */
  datamunge_algorithms_ThomasStep* steps; /**< Forward then reverse-row records (trace only). */
  size_t step_count;    /**< Number of records. */
} datamunge_algorithms_ThomasRun;

/** @brief A Poisson example system and its continuous reference. Release with datamunge_algorithms_ThomasGrid_free(). */
typedef struct datamunge_algorithms_ThomasGrid {
  double* sub;         /**< Below-diagonal values. */
  double* diagonal;    /**< Main diagonal. */
  double* super;       /**< Above-diagonal values. */
  double* rhs;         /**< Forcing pi^2 sin(pi x). */
  double* coordinates; /**< Interior points (i + 1) h. */
  double* exact;       /**< sin(pi x) at those points. */
  size_t n;            /**< Rows. */
} datamunge_algorithms_ThomasGrid;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_ThomasOptions datamunge_algorithms_ThomasOptions_default(void);

/** @brief Solves the n-row tridiagonal system.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Thomas finite inputs"); DATAMUNGE_LENGTH_ERROR
 *          ("Thomas rows"); DATAMUNGE_DOMAIN_ERROR ("Thomas zero pivot"); DATAMUNGE_OVERFLOW
 *          ("Thomas arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_thomas_run(const double* sub, const double* diag,
                                                                 const double* super, const double* rhs, size_t n,
                                                                 const datamunge_algorithms_ThomasOptions* options,
                                                                 datamunge_algorithms_ThomasRun* out);

/** @brief As datamunge_algorithms_thomas_run(), also recording both sweeps
 *         (additional DATAMUNGE_LENGTH_ERROR "Thomas history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_thomas_trace(const double* sub, const double* diag,
                                                                   const double* super, const double* rhs, size_t n,
                                                                   const datamunge_algorithms_ThomasOptions* options,
                                                                   datamunge_algorithms_ThomasRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ThomasRun_free(datamunge_algorithms_ThomasRun* run);

/** @brief The -u'' = pi^2 sin(pi x) system on n interior points of [0, 1] (h = 1 / (n + 1)).
 *  @param n At most 1000000.
 *  @param out Receives the grid (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Thomas fixture rows"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_thomas_poisson_example(size_t n,
                                                                             datamunge_algorithms_ThomasGrid* out);

/** @brief Releases a grid and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ThomasGrid_free(datamunge_algorithms_ThomasGrid* grid);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_THOMAS_H */
