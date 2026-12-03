/** @file sutherland_hodgman.h
 *  @brief Sutherland-Hodgman polygon clipping against an axis-aligned rectangle, with per-edge
 *         decisions and per-boundary walks.
 *
 *  Boundaries are processed left (0), right (1), bottom (2), top (3); crossings are computed by
 *  datamunge_algorithms_cohen_sutherland_clip() against the single half-plane.
 *
 *  C++: datamunge/algorithms/sutherland_hodgman.hpp wraps this API (datamunge::algorithms::
 *  sutherland_hodgman_run, sutherland_hodgman_trace, sutherland_hodgman_clip).
 *
 *  Reference: I. E. Sutherland and G. W. Hodgman (1974), Reentrant polygon clipping,
 *  Communications of the ACM 17(1), 32-42.
 */
#ifndef DATAMUNGE_ALGORITHMS_SUTHERLAND_HODGMAN_H
#define DATAMUNGE_ALGORITHMS_SUTHERLAND_HODGMAN_H

#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Vertex, work and history policies (zero disables a policy). */
typedef struct datamunge_algorithms_SutherlandOptions {
  size_t max_vertices;       /**< Input and per-phase output vertices (default 1000000). */
  size_t max_edge_visits;    /**< Edge classifications (default 20000000). */
  size_t max_history_values; /**< Decision/phase records plus copied point scalars (default 1000000). */
} datamunge_algorithms_SutherlandOptions;

/** @brief The default policies.
 *  @return {1000000, 20000000, 1000000}. */
DATAMUNGE_C_INLINE datamunge_algorithms_SutherlandOptions datamunge_algorithms_SutherlandOptions_default(void) {
  datamunge_algorithms_SutherlandOptions o = {1000000, 20000000, 1000000};
  return o;
}

/** @brief One classified edge of a trace. */
typedef struct datamunge_algorithms_SutherlandStep {
  int boundary;                          /**< 0 left, 1 right, 2 bottom, 3 top. */
  datamunge_algorithms_Point2D previous; /**< Previous input vertex. */
  datamunge_algorithms_Point2D current;  /**< Current input vertex. */
  bool previous_inside;                  /**< Inclusive half-plane test at previous. */
  bool current_inside;                   /**< Inclusive half-plane test at current. */
  datamunge_algorithms_Point2D emitted[2]; /**< Emitted points, in order. */
  size_t emitted_count;                    /**< Number of emitted points (0..2). */
} datamunge_algorithms_SutherlandStep;

/** @brief The output walk after one boundary of a trace. */
typedef struct datamunge_algorithms_SutherlandPhase {
  int boundary;  /**< Processed boundary. */
  size_t offset; /**< First point in the run's @c history_points. */
  size_t count;  /**< Number of points. */
} datamunge_algorithms_SutherlandPhase;

/** @brief Result of a clip. Release the members with datamunge_algorithms_SutherlandRun_free(). */
typedef struct datamunge_algorithms_SutherlandRun {
  datamunge_algorithms_Point2D* polygon; /**< Final clipped walk (NULL when empty). */
  size_t polygon_size;                   /**< Number of vertices. */
  size_t phases;                         /**< Processed boundaries. */
  size_t edge_visits;                    /**< Classified edges. */
  size_t intersections;                  /**< Crossings computed. */
  size_t emissions;                      /**< Output pushes across all phases. */
  datamunge_algorithms_SutherlandStep* steps;   /**< Edge decisions (trace only). */
  size_t step_count;                            /**< Number of steps. */
  datamunge_algorithms_SutherlandPhase* history; /**< Post-phase walks (trace only). */
  size_t history_count;                          /**< Number of phases recorded. */
  datamunge_algorithms_Point2D* history_points;  /**< Points of all recorded walks. */
  size_t history_points_size;                    /**< Number of history points. */
} datamunge_algorithms_SutherlandRun;

/** @brief Releases a run's members and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SutherlandRun_free(datamunge_algorithms_SutherlandRun* run);

/** @brief Clips @p polygon to [xmin, xmax] x [ymin, ymax].
 *  @param polygon Vertices (closed implicitly).
 *  @param n Number of vertices.
 *  @param xmin Left bound.
 *  @param ymin Bottom bound.
 *  @param xmax Right bound.
 *  @param ymax Top bound.
 *  @param options Policies.
 *  @param capture Whether to record steps and phases.
 *  @param[out] out The run; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("polygon finite bounds", "polygon bounds order",
 *          "polygon finite vertices"); DATAMUNGE_LENGTH_ERROR ("polygon complete vertices",
 *          "polygon edge visits", "polygon output", "polygon history", "polygon phase history capacity");
 *          DATAMUNGE_OVERFLOW ("polygon crossing lost" and the Cohen-Sutherland overflow errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sutherland_hodgman_run(
    const datamunge_algorithms_Point2D* polygon, size_t n, double xmin, double ymin, double xmax, double ymax,
    const datamunge_algorithms_SutherlandOptions* options, bool capture, datamunge_algorithms_SutherlandRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUTHERLAND_HODGMAN_H */
