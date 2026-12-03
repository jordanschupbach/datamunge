/** @file mesh2d.h
 *  @brief 2D triangular finite-element meshes: structured rectangles, Delaunay meshes of point
 *         clouds and boundary-node extraction.
 *
 *  Nodes are datamunge_geometry_Point2D and faces datamunge_geometry_Triangle index triples.
 *
 *  C++: datamunge/fem/mesh2d.hpp (Mesh2D, make_rectangular_mesh2d, make_mesh2d_from_points,
 *  boundary_nodes) wraps this API; the Mesh2D accessors stay inline C++.
 */
#ifndef DATAMUNGE_FEM_MESH2D_H
#define DATAMUNGE_FEM_MESH2D_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Structured mesh of [x0, x1] x [y0, y1]: nx * ny cells split into two counterclockwise
 *         triangles {v00, v10, v11} and {v00, v11, v01}; nodes row-major (x fastest), node
 *         (i, j) = (x0 + i dx, y0 + j dy) with dx = (x1 - x0) / nx, dy = (y1 - y0) / ny.
 *  @param nodes Receives (nx + 1)(ny + 1) nodes (datamunge_free).  @param node_count Their number.
 *  @param triangles Receives 2 nx ny faces (datamunge_free).  @param triangle_count Their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("make_rectangular_mesh2d: nx and ny must be
 *          positive", "make_rectangular_mesh2d: upper bounds must exceed lower bounds");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fem_make_rectangular_mesh2d(double x0, double y0, double x1, double y1,
                                                                       size_t nx, size_t ny,
                                                                       datamunge_geometry_Point2D** nodes,
                                                                       size_t* node_count,
                                                                       datamunge_geometry_Triangle** triangles,
                                                                       size_t* triangle_count);

/** @brief Delaunay faces of @p points (the mesh nodes are the points themselves).
 *  @param triangles Receives the faces (datamunge_free; NULL when none).  @param count Their number.
 *  @return DATAMUNGE_OK or a datamunge_geometry_delaunay_run() error. */
DATAMUNGE_C_API datamunge_status datamunge_fem_make_mesh2d_from_points(const datamunge_geometry_Point2D* points,
                                                                       size_t n,
                                                                       datamunge_geometry_Triangle** triangles,
                                                                       size_t* count);

/** @brief Ascending distinct endpoints (converted to int) of the edges used by exactly one face.
 *  @param triangles Faces.  @param count Their number.
 *  @param out Receives the node indices (datamunge_free; NULL when none).  @param out_count Their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fem_boundary_nodes(const datamunge_geometry_Triangle* triangles,
                                                              size_t count, int** out, size_t* out_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FEM_MESH2D_H */
