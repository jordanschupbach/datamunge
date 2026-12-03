/** @file lax_wendroff.h
 *  @brief Periodic Lax-Wendroff linear advection with exact copy paths, widened fallback and capture.
 *
 *  C++: datamunge/algorithms/lax_wendroff.hpp wraps this API (datamunge::algorithms::
 *  lax_wendroff_amplification, lax_wendroff_advection, lax_wendroff_analyze, lax_wendroff_trace).
 *
 *  Reference: P. D. Lax and B. Wendroff (1960), Systems of conservation laws, Comm. Pure Appl.
 *  Math. 13(2), 217-237.
 */
#ifndef DATAMUNGE_ALGORITHMS_LAX_WENDROFF_H
#define DATAMUNGE_ALGORITHMS_LAX_WENDROFF_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Arithmetic path of one cell update. */
typedef enum datamunge_algorithms_LaxWendroffCellKind {
  DATAMUNGE_ALGORITHMS_LAX_WENDROFF_GENERAL = 0,     /**< Three-point Taylor update. */
  DATAMUNGE_ALGORITHMS_LAX_WENDROFF_COPY_CENTER = 1, /**< Courant 0 identity. */
  DATAMUNGE_ALGORITHMS_LAX_WENDROFF_SHIFT_RIGHT = 2, /**< Courant +1 left-neighbor copy. */
  DATAMUNGE_ALGORITHMS_LAX_WENDROFF_SHIFT_LEFT = 3   /**< Courant -1 right-neighbor copy. */
} datamunge_algorithms_LaxWendroffCellKind;

/** @brief Work counters. */
typedef struct datamunge_algorithms_LaxWendroffWork {
  size_t steps;             /**< Completed steps. */
  size_t cell_updates;      /**< Cell updates. */
  size_t stencil_reads;     /**< Operand reads, three per cell. */
  size_t general_updates;   /**< Taylor updates. */
  size_t exact_copies;      /**< Copy-path updates. */
  size_t widened_updates;   /**< Updates using the long double fallback. */
  size_t diagnostics_cells; /**< Trace-only diagnostic observations. */
} datamunge_algorithms_LaxWendroffWork;

/** @brief Final grid and work. Release with datamunge_algorithms_LaxWendroffAnalysis_free(). */
typedef struct datamunge_algorithms_LaxWendroffAnalysis {
  double* values;                            /**< Final grid. */
  size_t value_count;                        /**< Grid size. */
  double courant;                            /**< a dt / dx. */
  bool allow_unstable;                       /**< CFL opt-out flag. */
  datamunge_algorithms_LaxWendroffWork work; /**< Counters. */
} datamunge_algorithms_LaxWendroffAnalysis;

/** @brief One cell update. */
typedef struct datamunge_algorithms_LaxWendroffCell {
  size_t step;                                   /**< Step. */
  size_t index;                                  /**< Cell. */
  size_t left_index;                             /**< Wrapped left neighbor. */
  size_t right_index;                            /**< Wrapped right neighbor. */
  double left;                                   /**< Old left value. */
  double center;                                 /**< Old center value. */
  double right;                                  /**< Old right value. */
  long double advective_term;                    /**< First-difference term (0 on copies). */
  long double diffusive_term;                    /**< Second-difference term (0 on copies). */
  double value;                                  /**< New value. */
  datamunge_algorithms_LaxWendroffCellKind kind; /**< Path. */
  bool widened;                                  /**< Whether the long double fallback ran. */
} datamunge_algorithms_LaxWendroffCell;

/** @brief Widened observations of one state. */
typedef struct datamunge_algorithms_LaxWendroffState {
  size_t completed_steps; /**< Completed steps. */
  long double time;       /**< completed_steps * dt. */
  long double mass;       /**< dx * sum. */
  long double l2_norm;    /**< sqrt(dx * sum of squares). */
  double minimum;         /**< Minimum value. */
  double maximum;         /**< Maximum value. */
} datamunge_algorithms_LaxWendroffState;

/** @brief Complete run. Release with datamunge_algorithms_LaxWendroffTrace_free(). */
typedef struct datamunge_algorithms_LaxWendroffTrace {
  double speed;                                      /**< a. */
  double spacing;                                    /**< dx. */
  double timestep;                                   /**< dt. */
  datamunge_algorithms_LaxWendroffAnalysis analysis; /**< Final grid and work. */
  double* states;                                    /**< state_count x grid-size states, row-major. */
  size_t state_count;                                /**< nsteps + 1. */
  datamunge_algorithms_LaxWendroffState* diagnostics; /**< One per state. */
  datamunge_algorithms_LaxWendroffCell* cells;       /**< nsteps * n cell updates. */
  size_t cell_count;                                 /**< Number of cells. */
  size_t captured_entries;                           /**< Logical record count. */
} datamunge_algorithms_LaxWendroffTrace;

/** @brief Von Neumann amplification factor 1 + nu^2 (cos t - 1) - i nu sin t.
 *  @param courant Finite Courant number.
 *  @param angle Finite phase angle.
 *  @param re Receives the real part.
 *  @param im Receives the imaginary part.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lax-Wendroff finite symbol inputs"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lax_wendroff_amplification(double courant, double angle,
                                                                                double* re, double* im);

/** @brief Advects a periodic grid @p nsteps steps (CFL enforced).
 *  @param u0 Finite nonempty grid.
 *  @param n Grid size.
 *  @param a Finite speed.
 *  @param dx Positive finite spacing.
 *  @param dt Nonnegative finite timestep.
 *  @param nsteps Nonnegative step count.
 *  @param out Receives n values (caller buffer).
 *  @return As datamunge_algorithms_lax_wendroff_analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lax_wendroff_advection(const double* u0, size_t n, double a,
                                                                            double dx, double dt, int nsteps,
                                                                            double* out);

/** @brief Advection with Courant number and work counts.
 *  @param u0 Finite nonempty grid.
 *  @param n Grid size.
 *  @param a Finite speed.
 *  @param dx Positive finite spacing.
 *  @param dt Nonnegative finite timestep.
 *  @param nsteps Nonnegative step count.
 *  @param allow_unstable Whether |Courant| > 1 is allowed.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lax-Wendroff shape/parameters", "Lax-Wendroff finite grid",
 *          "Lax-Wendroff requires abs(Courant)<=1"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lax_wendroff_analyze(const double* u0, size_t n, double a,
                                                                          double dx, double dt, int nsteps,
                                                                          bool allow_unstable,
                                                                          datamunge_algorithms_LaxWendroffAnalysis* out);

/** @brief Advection with every state, diagnostic and cell update recorded.
 *  @param u0 Finite nonempty grid.
 *  @param n Grid size.
 *  @param a Finite speed.
 *  @param dx Positive finite spacing.
 *  @param dt Nonnegative finite timestep.
 *  @param nsteps Nonnegative step count.
 *  @param allow_unstable Whether |Courant| > 1 is allowed.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lax_wendroff_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Lax-Wendroff trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lax_wendroff_trace(const double* u0, size_t n, double a,
                                                                        double dx, double dt, int nsteps,
                                                                        bool allow_unstable, size_t max_entries,
                                                                        datamunge_algorithms_LaxWendroffTrace* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LaxWendroffAnalysis_free(datamunge_algorithms_LaxWendroffAnalysis* analysis);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LaxWendroffTrace_free(datamunge_algorithms_LaxWendroffTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LAX_WENDROFF_H */
