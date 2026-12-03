/** @file voronoi.h
 *  @brief Voronoi diagram as the dual of the Delaunay triangulation (datamunge/geometry/delaunay.h).
 *
 *  Vertices are the circumcentres of the Delaunay faces; the cell of point i lists the
 *  circumcentres of its incident faces in ascending atan2 angle around it (stable for equal
 *  angles). Cells of hull points are the open finite part of the unbounded cell.
 *
 *  C++: datamunge/geometry/voronoi.hpp (detail::circumcenter, VoronoiDiagram, voronoi_diagram)
 *  wraps this API inline.
 *
 *  Reference: F. Aurenhammer (1991), Voronoi diagrams: a survey of a fundamental geometric data
 *  structure, ACM Computing Surveys 23(3), 345-405.
 */
#ifndef DATAMUNGE_GEOMETRY_VORONOI_H
#define DATAMUNGE_GEOMETRY_VORONOI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A Voronoi diagram; release with datamunge_geometry_VoronoiDiagram_free(). */
typedef struct datamunge_geometry_VoronoiDiagram {
  datamunge_geometry_Point2D* vertices;    /**< One circumcentre per Delaunay face. */
  size_t vertex_count;                     /**< Their number. */
  datamunge_geometry_Point2D* cell_points; /**< All cells' boundary points, cell after cell. */
  size_t* cell_offsets;                    /**< cell_count + 1 offsets into cell_points. */
  size_t cell_count;                       /**< One cell per input point. */
} datamunge_geometry_VoronoiDiagram;

/** @brief Circumcentre of triangle (a, b, c) by the determinant formula (unchecked: a degenerate
 *         triangle divides by zero). */
DATAMUNGE_C_API datamunge_geometry_Point2D datamunge_geometry_circumcenter(datamunge_geometry_Point2D a,
                                                                           datamunge_geometry_Point2D b,
                                                                           datamunge_geometry_Point2D c);

/** @brief Releases the arrays of @p d and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_VoronoiDiagram_free(datamunge_geometry_VoronoiDiagram* d);

/** @brief Voronoi diagram of @p points (fewer than 3 points or no face: no vertices, empty cells).
 *  @param points Points.  @param n Their number.  @param out Receives the diagram (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_geometry_delaunay_run() error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_voronoi_diagram(const datamunge_geometry_Point2D* points, size_t n,
                                                                    datamunge_geometry_VoronoiDiagram* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_VORONOI_H */
