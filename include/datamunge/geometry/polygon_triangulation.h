/** @file polygon_triangulation.h
 *  @brief Simple-polygon ear clipping with exact orientation signs (datamunge/geometry/orientation.h):
 *         complete simplicity validation, counterclockwise normalisation, counters and an optional
 *         candidate/clip trace.
 *
 *  C++: datamunge/geometry/polygon_triangulation.hpp (detail::point_in_triangle,
 *  triangulate_polygon, triangulate_polygon_run, triangulate_polygon_trace) wraps this API.
 *
 *  Reference: G. H. Meisters (1975), Polygons have ears, American Mathematical Monthly 82(6),
 *  648-651.
 */
#ifndef DATAMUNGE_GEOMETRY_POLYGON_TRIANGULATION_H
#define DATAMUNGE_GEOMETRY_POLYGON_TRIANGULATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps; zero disables each (C++ defaults 1000000 each). */
typedef struct datamunge_geometry_PolygonTriangulationOptions {
  size_t max_predicates;    /**< Exact orientation calls, validation included. */
  size_t max_trace_entries; /**< Retained trace entries (trace mode). */
} datamunge_geometry_PolygonTriangulationOptions;

/** @brief One candidate-ear decision (C++ PolygonEarCandidate). */
typedef struct datamunge_geometry_PolygonEarCandidate {
  size_t ring_size;                     /**< Remaining vertices before this candidate. */
  datamunge_geometry_Triangle triangle; /**< Previous, current and next vertex ids. */
  int orientation;                      /**< Exact local orientation. */
  size_t containment_tests;             /**< Containment queries before the first blocker. */
  int has_blocker;                      /**< 1 when a remaining vertex lies in the closed triangle. */
  size_t blocker;                       /**< First blocking id (when has_blocker). */
  int clipped;                          /**< 1 when this candidate was clipped. */
} datamunge_geometry_PolygonEarCandidate;

/** @brief One emitted ear and the ring after removing its centre (C++ PolygonEarClip). */
typedef struct datamunge_geometry_PolygonEarClip {
  datamunge_geometry_Triangle triangle; /**< Emitted face. */
  const size_t* remaining;              /**< Ring after the erase (points into the trace pool). */
  size_t remaining_count;               /**< Its size. */
} datamunge_geometry_PolygonEarClip;

/** @brief Faces, counters and (trace mode) the ring history. Release with
 *  datamunge_geometry_PolygonTriangulationTrace_free(). */
typedef struct datamunge_geometry_PolygonTriangulationTrace {
  datamunge_geometry_Triangle* triangles;             /**< n - 2 faces for a valid n >= 3. */
  size_t triangle_count;                              /**< Their number. */
  int reversed;                                       /**< 1 if an n > 3 clockwise ring was reversed. */
  size_t orientations;                                /**< Exact orientation calls. */
  size_t candidates;                                  /**< Candidate centres inspected. */
  size_t containment_tests;                           /**< Containment queries. */
  size_t* initial_ring;                               /**< Ring after normalisation (trace mode). */
  size_t initial_ring_count;                          /**< Its size. */
  datamunge_geometry_PolygonEarCandidate* candidate_log; /**< Candidates (trace mode). */
  size_t candidate_log_count;                         /**< Their number. */
  datamunge_geometry_PolygonEarClip* clips;           /**< Clips (trace mode). */
  size_t clip_count;                                  /**< Their number. */
  size_t* ring_pool;                                  /**< Storage behind clips[].remaining. */
} datamunge_geometry_PolygonTriangulationTrace;

/** @brief Closed-triangle containment by rounded double cross signs (no sign of both kinds). */
DATAMUNGE_C_API int datamunge_geometry_point_in_triangle(datamunge_geometry_Point2D p, datamunge_geometry_Point2D a,
                                                         datamunge_geometry_Point2D b, datamunge_geometry_Point2D c);

/** @brief The C++ default caps (1000000 each). */
DATAMUNGE_C_API datamunge_geometry_PolygonTriangulationOptions datamunge_geometry_PolygonTriangulationOptions_default(
    void);

/** @brief Releases the arrays of @p t and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_PolygonTriangulationTrace_free(datamunge_geometry_PolygonTriangulationTrace* t);

/** @brief Validates the boundary (finite, no duplicate vertex, no overlapping adjacent edges, no
 *         self-intersection or touch, nonzero area) and ear-clips it.
 *  @param polygon Vertices.  @param n Their number (fewer than 3 gives no faces).
 *  @param options Caps (NULL for the defaults).  @param capture Nonzero to keep the trace.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("triangulation finite coordinates required",
 *          "triangulation duplicate vertex", "triangulation overlapping adjacent edges",
 *          "triangulation self-intersection/touch", "triangulation zero-area boundary");
 *          DATAMUNGE_LENGTH_ERROR ("triangulation predicate policy", "polygon triangulation history
 *          policy"); DATAMUNGE_RUNTIME_ERROR ("validated polygon ear search stalled", "triangulation
 *          final triangle degenerate"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_triangulate_polygon_run(
    const datamunge_geometry_Point2D* polygon, size_t n,
    const datamunge_geometry_PolygonTriangulationOptions* options, int capture,
    datamunge_geometry_PolygonTriangulationTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_POLYGON_TRIANGULATION_H */
