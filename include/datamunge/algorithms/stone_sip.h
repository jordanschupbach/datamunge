/** @file stone_sip.h
 *  @brief Stone's strongly implicit procedure (SIP) for five-point grid systems: incomplete LU
 *         factorization with fill cancellation alpha, then repeated residual corrections.
 *
 *  Grids are row-major nx x ny; coefficient arrays hold the center (Ap), west (Aw), east (Ae),
 *  south (As) and north (An) couplings, zero across the boundary.
 *
 *  C++: datamunge/algorithms/stone_sip.hpp wraps this API (datamunge::algorithms::stone_sip_run,
 *  stone_sip_trace, stone_sip, stone_poisson_example).
 *
 *  Reference: H. L. Stone (1968), Iterative Solution of Implicit Approximations of
 *  Multidimensional Partial Differential Equations, SIAM J. Numer. Anal. 5(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_STONE_SIP_H
#define DATAMUNGE_ALGORITHMS_STONE_SIP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls and work limits (zero disables a size_t limit). */
typedef struct datamunge_algorithms_StoneOptions {
  double alpha;              /**< Fill-cancellation factor in [0, 1) (default 0.92). */
  int max_iterations;        /**< Correction cap, nonnegative (default 2000). */
  double tolerance;          /**< Residual threshold, finite and nonnegative (default 1e-10). */
  size_t max_cells;          /**< Grid cells (default 1000000). */
  size_t max_grid_visits;    /**< Factor, residual, triangular and correction visits (default 200000000). */
  size_t max_history_values; /**< Retained factor and iterate values when tracing (default 1000000). */
} datamunge_algorithms_StoneOptions;

/** @brief Read-only grid input; every array must hold nx*ny finite values. */
typedef struct datamunge_algorithms_StoneGridView {
  int nx;                       /**< Horizontal order. */
  int ny;                       /**< Vertical order. */
  const double* Ap; size_t Ap_size; /**< Center coefficients. */
  const double* Aw; size_t Aw_size; /**< West coefficients. */
  const double* Ae; size_t Ae_size; /**< East coefficients. */
  const double* As; size_t As_size; /**< South coefficients. */
  const double* An; size_t An_size; /**< North coefficients. */
  const double* b;  size_t b_size;  /**< Right-hand side. */
} datamunge_algorithms_StoneGridView;

/** @brief An owned grid with a manufactured solution. Release with datamunge_algorithms_StoneGrid_free(). */
typedef struct datamunge_algorithms_StoneGrid {
  int nx;        /**< Horizontal order. */
  int ny;        /**< Vertical order. */
  size_t n;      /**< nx * ny. */
  double* Ap;    /**< Center coefficients. */
  double* Aw;    /**< West coefficients. */
  double* Ae;    /**< East coefficients. */
  double* As;    /**< South coefficients. */
  double* An;    /**< North coefficients. */
  double* b;     /**< Right-hand side A * known. */
  double* known; /**< Manufactured solution. */
} datamunge_algorithms_StoneGrid;

/** @brief One factored cell. */
typedef struct datamunge_algorithms_StoneFactorStep {
  size_t index;             /**< Row-major cell. */
  double west_denominator;  /**< 1 + alpha * Un[west] (1 at the west boundary). */
  double south_denominator; /**< 1 + alpha * Ue[south] (1 at the south boundary). */
  double first_fill;        /**< alpha * Lw * Un[west]. */
  double second_fill;       /**< alpha * Ls * Ue[south]. */
} datamunge_algorithms_StoneFactorStep;

/** @brief One iterate (x is owned by the run). */
typedef struct datamunge_algorithms_StoneIteration {
  int iteration;   /**< Completed corrections (0 initially). */
  double residual; /**< ||b - A x||. */
  double* x;       /**< n coordinates. */
} datamunge_algorithms_StoneIteration;

/** @brief Solve result, factors, work counters and optional history.
 *  Release with datamunge_algorithms_StoneRun_free(). */
typedef struct datamunge_algorithms_StoneRun {
  size_t n;                   /**< Cells. */
  double* x;                  /**< Final iterate. */
  int iterations;             /**< Completed corrections. */
  double residual;            /**< ||b - A x|| at x. */
  bool converged;             /**< residual <= tolerance. */
  double initial_residual;    /**< Residual of x = 0. */
  double* Lw;                 /**< West lower factor. */
  double* Ls;                 /**< South lower factor. */
  double* Lp;                 /**< Lower diagonal. */
  double* Ue;                 /**< East upper factor. */
  double* Un;                 /**< North upper factor. */
  size_t factorized_cells;    /**< Cells factored. */
  size_t residual_products;   /**< Stencil products in residual checks. */
  size_t triangular_cells;    /**< Forward/back substitution visits. */
  size_t correction_assignments; /**< Iterate coordinate updates. */
  datamunge_algorithms_StoneFactorStep* factors; /**< Factor records (trace only). */
  size_t factor_count;        /**< Number of factor records. */
  datamunge_algorithms_StoneIteration* history;  /**< Initial and post-correction iterates (trace only). */
  size_t history_count;       /**< Number of iterates. */
  double* history_x;          /**< Storage behind history[k].x. */
} datamunge_algorithms_StoneRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_StoneOptions datamunge_algorithms_StoneOptions_default(void);

/** @brief Factors and iterates until the residual is within tolerance or the cap is reached.
 *  @param grid The system.
 *  @param options Controls (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SIP: controls", "SIP: dimensions",
 *          "SIP: complete vectors", "SIP: finite input", "SIP: boundary coefficients");
 *          DATAMUNGE_LENGTH_ERROR ("SIP: cells capacity", "SIP: cells policy", "SIP: actual grid visits");
 *          DATAMUNGE_DOMAIN_ERROR ("SIP: factor denominator", "SIP: zero incomplete pivot");
 *          DATAMUNGE_OVERFLOW ("SIP: arithmetic range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stone_sip_run(const datamunge_algorithms_StoneGridView* grid,
                                                                    const datamunge_algorithms_StoneOptions* options,
                                                                    datamunge_algorithms_StoneRun* out);

/** @brief As datamunge_algorithms_stone_sip_run(), also recording factors and iterates
 *         (additional DATAMUNGE_LENGTH_ERROR "SIP: history", "SIP: history capacity",
 *         "SIP: iterate capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stone_sip_trace(const datamunge_algorithms_StoneGridView* grid,
                                                                      const datamunge_algorithms_StoneOptions* options,
                                                                      datamunge_algorithms_StoneRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StoneRun_free(datamunge_algorithms_StoneRun* run);

/** @brief Five-point Poisson grid (center 4, neighbors -1) with a manufactured solution drawn
 *         uniformly from [-1, 1) by the library sampler over MT19937 seeded @p seed.
 *  @param nx Horizontal order (>= 1).
 *  @param ny Vertical order (>= 1).
 *  @param seed Engine seed.
 *  @param out Receives the grid (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SIP: fixture dimensions");
 *          DATAMUNGE_LENGTH_ERROR ("SIP: cells policy" above 1000000 cells); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stone_poisson_example(int nx, int ny, uint32_t seed,
                                                                            datamunge_algorithms_StoneGrid* out);

/** @brief Releases a grid and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StoneGrid_free(datamunge_algorithms_StoneGrid* grid);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STONE_SIP_H */
