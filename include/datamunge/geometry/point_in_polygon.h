/** @file point_in_polygon.h
 *  @brief Exact even-odd ray decisions with explicit boundary classification.
 *
 *  Each edge decision uses the exact orientation sign of the stored binary64 coordinates
 *  (geometry/orientation.h) instead of a floating ray intersection.
 *
 *  C++: datamunge/geometry/point_in_polygon.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_POINT_IN_POLYGON_H
#define DATAMUNGE_GEOMETRY_POINT_IN_POLYGON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Query location (values match C++ PolygonLocation). */
typedef enum datamunge_geometry_PolygonLocation {
  DATAMUNGE_GEOMETRY_POLYGON_OUTSIDE = 0,  /**< Even parity and on no closed edge. */
  DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY = 1, /**< On some inclusive edge. */
  DATAMUNGE_GEOMETRY_POLYGON_INSIDE = 2    /**< Odd parity and on no closed edge. */
} datamunge_geometry_PolygonLocation;

/** @brief One predecessor-to-current edge test of the ray traversal. */
typedef struct datamunge_geometry_PolygonRayEdge {
  size_t previous;  /**< Previous vertex index (the last vertex closes the path). */
  size_t current;   /**< Current vertex index. */
  int straddles;    /**< Half-open y-straddle test (nonzero = true). */
  int orientation;  /**< Exact orientation(current, previous, query) in {-1, 0, 1}. */
  int boundary;     /**< Query on this inclusive edge. */
  int toggled;      /**< Strict rightward crossing toggled the parity. */
  int inside_after; /**< Parity after this edge. */
} datamunge_geometry_PolygonRayEdge;

/** @brief Parity, location and optional edge history. Release with
 *  datamunge_geometry_PolygonRayTrace_free(). */
typedef struct datamunge_geometry_PolygonRayTrace {
  int inside;                                  /**< Semi-open even-odd parity. */
  datamunge_geometry_PolygonLocation location; /**< Boundary-aware classification. */
  datamunge_geometry_PolygonRayEdge* edges;    /**< Edge records (capture only). */
  size_t edge_count;                           /**< Number of records. */
} datamunge_geometry_PolygonRayTrace;

/** @brief Runs the ray traversal of @p point against the closed path @p vertices.
 *  @param point Query point.  @param vertices Closed path vertices.  @param n Their number.
 *  @param capture Nonzero to record one entry per edge.
 *  @param max_edges Record cap when capturing; zero disables.
 *  @param out Receives the result (zeroed on failure; empty path is outside).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("point in polygon requires finite coordinates");
 *          DATAMUNGE_LENGTH_ERROR ("polygon ray history cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_point_in_polygon_run(datamunge_geometry_Point2D point,
                                                                         const datamunge_geometry_Point2D* vertices,
                                                                         size_t n, int capture, size_t max_edges,
                                                                         datamunge_geometry_PolygonRayTrace* out);

/** @brief Releases the edge records of @p trace (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_geometry_PolygonRayTrace_free(datamunge_geometry_PolygonRayTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_POINT_IN_POLYGON_H */
