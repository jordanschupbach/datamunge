/** @file fem_plots.h
 *  @brief Figures for two-dimensional finite-element results in C: element L2 errors and the
 *         mesh, field and error panels, written into plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors and callback failures pass through.
 *
 *  C++: datamunge/fem/fem_plots.hpp (`element_l2_errors()`, `plot_fem_2d()`; the C++ wrapper lays
 *  the panels out in an RLayout).
 */
#ifndef DATAMUNGE_FEM_FEM_PLOTS_H
#define DATAMUNGE_FEM_FEM_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An exact solution u(x, y).
 *  @param user The caller's pointer.
 *  @param x,y The point.
 *  @param out Receives u(x, y).
 *  @return DATAMUNGE_OK, or a failure that stops the caller. */
typedef datamunge_status (*datamunge_fem_ExactSolution)(void* user, double x, double y, double* out);

/** @brief Default single-row arrangement of the generated FEM panels.
 *  @par Example
 *  @code{.c}
 *  const datamunge_fem_PlotLayout2D layout = datamunge_fem_plot_fem_2d_layout(0);
 *  // layout.width == 1100
 *  @endcode
 *  @see datamunge_fem_plot_fem_2d_layout() */
typedef struct datamunge_fem_PlotLayout2D {
  size_t columns; /**< Mesh and field columns, plus the optional error column. */
  size_t width;   /**< Default canvas width in pixels. */
  size_t height;  /**< Default canvas height in pixels. */
} datamunge_fem_PlotLayout2D;

/** @brief Return the recommended dimensions for the native FEM panels.
 *  @param with_error Nonzero when the caller supplies an exact solution and draws the error panel.
 *  @return Single-row layout with panels in mesh, field, error order.
 *  @par Example
 *  @code{.c}
 *  const datamunge_fem_PlotLayout2D layout = datamunge_fem_plot_fem_2d_layout(1);
 *  // layout.columns == 3
 *  @endcode */
DATAMUNGE_C_API datamunge_fem_PlotLayout2D datamunge_fem_plot_fem_2d_layout(int with_error);

/** @brief L2 error of a P1 field on each triangle by the edge-midpoint rule.
 *  @param nodes,n_nodes Mesh nodes.
 *  @param triangles,n_triangles Mesh triangles (node indices).
 *  @param u,n_u Nodal values (one per node).
 *  @param exact,user The exact solution, evaluated at each edge midpoint in triangle order.
 *  @param out Receives @p n_triangles errors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("element_l2_errors: empty mesh",
 *          "element_l2_errors: one value per mesh node", "element_l2_errors: triangle refers to a
 *          missing node"), or the callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_fem_element_l2_errors(const datamunge_geometry_Point2D* nodes,
                                                                size_t n_nodes,
                                                                const datamunge_geometry_Triangle* triangles,
                                                                size_t n_triangles, const double* u, size_t n_u,
                                                                datamunge_fem_ExactSolution exact, void* user,
                                                                double* out);

/** @brief Draws the panels of the C++ plot_fem_2d() figure: the mesh with boundary nodes, the
 *         field (each triangle filled by the mean of its nodal values, with a colour bar) and,
 *         when @p exact is given, each triangle's L2 error on a log colour scale.
 *  @param mesh,field Builders of the mesh and field panels.
 *  @param error Builder of the error panel (used only when @p exact is non-NULL).
 *  @param nodes,n_nodes,triangles,n_triangles The mesh.
 *  @param u,n_u Nodal values.
 *  @param boundary,n_boundary Boundary node indices drawn as larger dots.
 *  @param value_label Name of the field.
 *  @param exact,user Optional exact solution (NULL for none).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fem_2d: empty mesh", "plot_fem_2d: one
 *          value per mesh node", "plot_fem_2d: triangle refers to a missing node", "plot_fem_2d:
 *          boundary node out of range", "plot_fem_2d: degenerate triangle", verb errors),
 *          DATAMUNGE_NO_MEMORY, or the callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_fem_plot_fem_2d(datamunge_plot_PlotBuilder* mesh,
                                                          datamunge_plot_PlotBuilder* field,
                                                          datamunge_plot_PlotBuilder* error,
                                                          const datamunge_geometry_Point2D* nodes, size_t n_nodes,
                                                          const datamunge_geometry_Triangle* triangles,
                                                          size_t n_triangles, const double* u, size_t n_u,
                                                          const int* boundary, size_t n_boundary,
                                                          datamunge_text value_label,
                                                          datamunge_fem_ExactSolution exact, void* user);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FEM_FEM_PLOTS_H */
