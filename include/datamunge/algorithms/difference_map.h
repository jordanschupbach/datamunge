/** @file difference_map.h
 *  @brief Elser's difference map for finding a point in the intersection of two sets given their
 *         projections, with complete iteration histories, plus two elementary projections.
 *
 *  C++: datamunge/algorithms/difference_map.hpp wraps this API (datamunge::algorithms::difference_map,
 *  difference_map_trace, difference_map_history_cost, project_affine_hyperplane, project_finite_set).
 *
 *  Reference: V. Elser (2003), Phase retrieval by iterated projections, JOSA A 20, 40-55.
 */
#ifndef DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_H
#define DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A projection callback: writes P(x) into @p out (capacity @p n) and its length into
 *  @p out_size. A length other than @p n is reported as a dimension mismatch (and @p out is then not
 *  read). A non-OK status stops the iteration and is returned. */
typedef datamunge_status (*datamunge_algorithms_difference_projection_fn)(void* user, const double* x, size_t n,
                                                                          double* out, size_t* out_size);

/** @brief Final estimate. Release with datamunge_algorithms_DifferenceMapResult_free(). */
typedef struct datamunge_algorithms_DifferenceMapResult {
  double* solution;   /**< Last B-side cross estimate, or P_B(x0) with zero budget. */
  size_t solution_size; /**< Dimension. */
  int iterations;     /**< Completed updates. */
  double residual;    /**< Last step norm (0 if none). */
  bool converged;     /**< Whether step < tol stopped the iteration. */
} datamunge_algorithms_DifferenceMapResult;

/** @brief Stopping reason. */
typedef enum datamunge_algorithms_DifferenceMapStop {
  DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_STEP_TOLERANCE = 0, /**< Step norm below tol. */
  DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_ITERATION_LIMIT = 1 /**< Budget exhausted. */
} datamunge_algorithms_DifferenceMapStop;

/** @brief One update. vectors holds 8 consecutive length-n blocks: x_before, projection_a,
 *  projection_b, f_a, f_b, estimate_a, estimate_b, x_after. */
typedef struct datamunge_algorithms_DifferenceMapStep {
  int iteration;    /**< One-based update number. */
  double* vectors;  /**< 8*n values. */
  double step_norm; /**< Norm of the applied displacement. */
  double gap_norm;  /**< Norm of estimate_a - estimate_b. */
} datamunge_algorithms_DifferenceMapStep;

/** @brief Work counts. */
typedef struct datamunge_algorithms_DifferenceMapWork {
  size_t projection_a_calls; /**< A calls. */
  size_t projection_b_calls; /**< B calls. */
  size_t coordinate_updates; /**< Coordinate additions. */
  size_t history_entries;    /**< Retained records plus their values. */
} datamunge_algorithms_DifferenceMapWork;

/** @brief Complete history. Release with datamunge_algorithms_DifferenceMapTrace_free(). */
typedef struct datamunge_algorithms_DifferenceMapTrace {
  datamunge_algorithms_DifferenceMapResult result; /**< Result. */
  size_t dimension;                                /**< n. */
  double* initial;                                 /**< x0 (n values). */
  double* final_iterate;                           /**< Final x (n values). */
  datamunge_algorithms_DifferenceMapStep* steps;   /**< Updates. */
  size_t step_count;                               /**< Number of updates. */
  datamunge_algorithms_DifferenceMapWork work;     /**< Work. */
  datamunge_algorithms_DifferenceMapStop stop;     /**< Stopping reason. */
  double beta;                                     /**< Relaxation. */
  double tolerance;                                /**< Tolerance. */
  int max_iterations;                              /**< Budget. */
} datamunge_algorithms_DifferenceMapTrace;

/** @brief Entries one step retains: 1 + 8*dimension.
 *  @param dimension n.
 *  @param out Receives the cost.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("difference_map: history cost overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_difference_map_history_cost(size_t dimension, size_t* out);

/** @brief Runs the difference map from @p x0.
 *  @param proj_a Projection onto A (NULL is rejected).
 *  @param user_a Its context.
 *  @param proj_b Projection onto B (NULL is rejected).
 *  @param user_b Its context.
 *  @param x0 Finite start (n values).
 *  @param n Dimension.
 *  @param beta Nonzero finite relaxation.
 *  @param max_iter Nonnegative budget.
 *  @param tol Nonnegative finite step tolerance.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("difference_map: empty projection or invalid controls",
 *          "<who>: projection dimension mismatch", "<who>: nonfinite vector"); DATAMUNGE_OVERFLOW
 *          ("difference_map: nonfinite computed arithmetic"); DATAMUNGE_LENGTH_ERROR; a callback status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_difference_map(
    datamunge_algorithms_difference_projection_fn proj_a, void* user_a,
    datamunge_algorithms_difference_projection_fn proj_b, void* user_b, const double* x0, size_t n, double beta,
    int max_iter, double tol, datamunge_algorithms_DifferenceMapResult* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_DifferenceMapResult_free(datamunge_algorithms_DifferenceMapResult* result);

/** @brief The same iteration with every update recorded.
 *  @param proj_a Projection onto A.
 *  @param user_a Its context.
 *  @param proj_b Projection onto B.
 *  @param user_b Its context.
 *  @param x0 Start.
 *  @param n Dimension.
 *  @param beta Relaxation.
 *  @param max_iter Budget.
 *  @param tol Tolerance.
 *  @param max_history_entries Cap on retained entries; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_difference_map(), plus DATAMUNGE_LENGTH_ERROR ("difference_map: actual
 *          history cap or capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_difference_map_trace(
    datamunge_algorithms_difference_projection_fn proj_a, void* user_a,
    datamunge_algorithms_difference_projection_fn proj_b, void* user_b, const double* x0, size_t n, double beta,
    int max_iter, double tol, size_t max_history_entries, datamunge_algorithms_DifferenceMapTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DifferenceMapTrace_free(datamunge_algorithms_DifferenceMapTrace* trace);

/** @brief Orthogonal projection onto {y : normal.y = offset} (long double intermediates).
 *  @param point Finite point (n > 0 values).
 *  @param n Dimension.
 *  @param normal Finite nonzero normal.
 *  @param normal_size Its length (must be n).
 *  @param offset Finite offset.
 *  @param out Receives n values (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_project_affine_hyperplane(const double* point, size_t n,
                                                                                const double* normal,
                                                                                size_t normal_size, double offset,
                                                                                double* out);

/** @brief Nearest member of a finite set (first on ties); points are compressed rows.
 *  @param point Finite point.
 *  @param n Dimension.
 *  @param values Member coordinates.
 *  @param offsets count+1 row offsets into values.
 *  @param count Number of members (positive).
 *  @param out Receives the index of the nearest member.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("project_finite_set: empty set", ...); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_project_finite_set(const double* point, size_t n,
                                                                         const double* values, const size_t* offsets,
                                                                         size_t count, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_H */
