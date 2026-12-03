/** @file gjk.h
 *  @brief Planar Gilbert-Johnson-Keerthi distance between convex hulls of two point clouds.
 *
 *  Support points are the first maximum of a checked dot-product scan; the simplex is reduced
 *  with the ordered Voronoi-region tests of Ericson (2005, sections 5.1.2 and 5.1.5). Every
 *  arithmetic intermediate is checked for finiteness.
 *
 *  C++: datamunge/geometry/gjk.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_GJK_H
#define DATAMUNGE_GEOMETRY_GJK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Return branch. */
typedef enum datamunge_geometry_GjkStopReason {
  DATAMUNGE_GEOMETRY_GJK_STOP_EMPTY_INPUT = 0,              /**< An input cloud is empty. */
  DATAMUNGE_GEOMETRY_GJK_STOP_NEAR_ORIGIN = 1,              /**< Squared closest norm below 1e-20. */
  DATAMUNGE_GEOMETRY_GJK_STOP_PROGRESS_TOLERANCE = 2,       /**< Support improvement below 1e-10. */
  DATAMUNGE_GEOMETRY_GJK_STOP_TRIANGLE_CONTAINS_ORIGIN = 3, /**< Triangle inside branch. */
  DATAMUNGE_GEOMETRY_GJK_STOP_ITERATION_LIMIT = 4           /**< Loop budget exhausted. */
} datamunge_geometry_GjkStopReason;

/** @brief Event emission point. */
typedef enum datamunge_geometry_GjkEventKind {
  DATAMUNGE_GEOMETRY_GJK_EVENT_INITIAL = 0,         /**< Initial support point. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_DIRECTION = 1,       /**< Before support: squared norm. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_SUPPORT = 2,         /**< New support point and improvement. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_SEGMENT = 3,         /**< Two-point reduction. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_TRIANGLE = 4,        /**< Three-point outside reduction. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_TRIANGLE_INSIDE = 5, /**< Inside branch. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_NEAR = 6,            /**< Near-origin exit. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_PROGRESS = 7,        /**< Progress-tolerance exit. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_LIMIT = 8,           /**< Iteration-budget exit. */
  DATAMUNGE_GEOMETRY_GJK_EVENT_EMPTY = 9            /**< Empty-input exit. */
} datamunge_geometry_GjkEventKind;

/** @brief Operation counters. */
typedef struct datamunge_geometry_GjkWork {
  size_t support_calls;       /**< Cloud scans, two per Minkowski query. */
  size_t support_dots;        /**< Support dot products. */
  size_t support_comparisons; /**< Strict support comparisons. */
  size_t iterations;          /**< Loop visits. */
  size_t progress_checks;     /**< Improvement comparisons. */
  size_t segment_reductions;  /**< Two-point reductions. */
  size_t triangle_reductions; /**< Three-point reductions. */
} datamunge_geometry_GjkWork;

/** @brief Result of one execution. */
typedef struct datamunge_geometry_GjkRun {
  double distance;                           /**< Returned approximation. */
  datamunge_geometry_Point2D closest;        /**< Last working closest point. */
  datamunge_geometry_Point2D simplex[3];     /**< Final feature (simplex_size active, rest zero). */
  size_t simplex_size;                       /**< Active feature entries. */
  datamunge_geometry_GjkStopReason stop;     /**< Return branch. */
  datamunge_geometry_GjkWork work;           /**< Counters. */
} datamunge_geometry_GjkRun;

/** @brief One state record. */
typedef struct datamunge_geometry_GjkEvent {
  datamunge_geometry_GjkEventKind kind;  /**< Emission point. */
  size_t iteration;                      /**< Loop index (budget for limit). */
  size_t support_a;                      /**< Last winning index in the first cloud. */
  size_t support_b;                      /**< Last winning index in the second cloud. */
  datamunge_geometry_Point2D point;      /**< Closest or support point by kind. */
  datamunge_geometry_Point2D direction;  /**< Search direction. */
  double value;                          /**< Squared norm, improvement, norm or zero by kind. */
  datamunge_geometry_Point2D simplex[3]; /**< Active feature, unused slots zero. */
  size_t simplex_size;                   /**< Active feature size. */
} datamunge_geometry_GjkEvent;

/** @brief Run plus events. Release with datamunge_geometry_GjkTrace_free(). */
typedef struct datamunge_geometry_GjkTrace {
  datamunge_geometry_GjkRun run;       /**< Result. */
  datamunge_geometry_GjkEvent* events; /**< Records in execution order. */
  size_t event_count;                  /**< Number of records. */
} datamunge_geometry_GjkTrace;

/** @brief Stable reason name ("empty_input", "near_origin", ...; "unknown" otherwise). */
DATAMUNGE_C_API const char* datamunge_geometry_gjk_stop_name(datamunge_geometry_GjkStopReason reason);

/** @brief Runs GJK on clouds @p a and @p b.
 *  @param a First cloud.  @param na Its size.  @param b Second cloud.  @param nb Its size.
 *  @param max_iterations Loop budget.  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GJK: finite coordinates required");
 *          DATAMUNGE_OVERFLOW ("GJK: nonfinite arithmetic intermediate"); DATAMUNGE_LENGTH_ERROR
 *          ("GJK: operation counter overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_gjk_distance_run(const datamunge_geometry_Point2D* a, size_t na,
                                                                     const datamunge_geometry_Point2D* b, size_t nb,
                                                                     size_t max_iterations,
                                                                     datamunge_geometry_GjkRun* out);

/** @brief Runs GJK and records every state event.
 *  @param max_records Complete record quota; zero disables.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_geometry_gjk_distance_run(), plus DATAMUNGE_LENGTH_ERROR ("GJK: complete
 *          record quota/capacity exceeded") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_gjk_distance_trace(const datamunge_geometry_Point2D* a, size_t na,
                                                                       const datamunge_geometry_Point2D* b, size_t nb,
                                                                       size_t max_iterations, size_t max_records,
                                                                       datamunge_geometry_GjkTrace* out);

/** @brief Releases the events of @p trace (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_geometry_GjkTrace_free(datamunge_geometry_GjkTrace* trace);

/** @brief Vertices center + radius (cos, sin)(rotation + 2 pi i / sides).
 *  @param max_vertices Vertex quota; zero disables.  @param out Receives sides points (datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("regular_polygon: finite center/radius/rotation,
 *          nonnegative radius and at least three sides required"); DATAMUNGE_LENGTH_ERROR
 *          ("regular_polygon: whole vertex count exceeds quota/capacity"); DATAMUNGE_OVERFLOW ("GJK:
 *          nonfinite arithmetic intermediate"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_regular_polygon(datamunge_geometry_Point2D center, double radius,
                                                                    size_t sides, double rotation, size_t max_vertices,
                                                                    datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_GJK_H */
