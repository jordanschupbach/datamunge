/** @file jump_walk_analysis.h
 *  @brief Deterministic point-location fixtures and graphics of an existing walk.
 *  C++: datamunge/geometry/jump_walk_analysis.hpp. */
#ifndef DATAMUNGE_GEOMETRY_JUMP_WALK_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_JUMP_WALK_ANALYSIS_H

#include <datamunge/geometry/jump_and_walk.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Number of sites in the original seed-7 fixture. */
#define DATAMUNGE_GEOMETRY_JUMP_WALK_DEMO_POINTS 60

/** @brief Own the original point coordinates and strict CCW faces of a regular mesh.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_LocateMesh mesh = {0};
 *  datamunge_geometry_LocateMesh_free(&mesh);
 *  @endcode */
typedef struct datamunge_geometry_LocateMesh {
  datamunge_geometry_Point2D* points; /**< Original points in row-major order. */
  size_t point_count; /**< Number of original points. */
  datamunge_geometry_Triangle* triangles; /**< Faces in cell-row, cell-column, two-face order. */
  size_t triangle_count; /**< Number of faces. */
} datamunge_geometry_LocateMesh;

/** @brief Borrow original mesh and recorded steps/tests for display.
 *  Each nonempty array holds packed records with the byte layout of its corresponding
 *  native type. No underlying locator is needed.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_LocateDisplay display = {mesh.points, mesh.point_count,
 *      mesh.triangles, mesh.triangle_count, trace.steps, trace.step_count,
 *      trace.tests, trace.test_count, trace.analysis.query, trace.analysis.triangle,
 *      trace.analysis.stop};
 *  @endcode */
typedef struct datamunge_geometry_LocateDisplay {
  const void* points; /**< Borrowed datamunge_geometry_Point2D records. */
  size_t point_count; /**< Number of points. */
  const void* triangles; /**< Borrowed datamunge_geometry_Triangle records. */
  size_t triangle_count; /**< Number of faces. */
  const void* steps; /**< Borrowed datamunge_geometry_LocateStep records. */
  size_t step_count; /**< Number of steps. */
  const void* tests; /**< Borrowed datamunge_geometry_LocateTest records. */
  size_t test_count; /**< Number of tests. */
  datamunge_geometry_Point2D query; /**< Actual query coordinates. */
  int triangle; /**< Located face, or -1 on another outcome. */
  datamunge_geometry_LocateStop stop; /**< Actual termination category. */
} datamunge_geometry_LocateDisplay;

/** @brief Generate the original sixty sites using the fixed reference MT19937 mapping.
 *  @param out Receives the allocated point array on success. Release with datamunge_free().
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_Point2D* sites = NULL;
 *  if (datamunge_geometry_jump_walk_demo_points(&sites) == DATAMUNGE_OK)
 *    datamunge_free(sites);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jump_walk_demo_points(datamunge_geometry_Point2D** out);

/** @brief Generate a regular grid with the same diagonal in every cell.
 *  @param side Cells per axis, positive and at most 2^26.
 *  @param max_records Optional total point and face quota. Zero disables it.
 *  @param out Receives an owned mesh on success. Release it before reuse.
 *  @return DATAMUNGE_OK or a shape, extent, quota or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_LocateMesh mesh = {0};
 *  if (datamunge_geometry_jump_walk_grid(2, 17, &mesh) == DATAMUNGE_OK)
 *    datamunge_geometry_LocateMesh_free(&mesh);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jump_walk_grid(
    size_t side, size_t max_records, datamunge_geometry_LocateMesh* out);

/** @brief Release owned mesh arrays and reset counts.
 *  @param mesh Owned mesh, zero-initialized output, or NULL. */
DATAMUNGE_C_API void datamunge_geometry_LocateMesh_free(datamunge_geometry_LocateMesh* mesh);

/** @brief Render the first recorded negative-edge test as a four-node method diagram.
 *  @param trace Borrowed display data. Only the tested endpoints and query are rendered.
 *  @param out Receives the owned diagram on success. Release with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or an absent-test, visited-field, graphics or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Diagram* diagram = NULL;
 *  if (datamunge_geometry_jump_walk_diagram(&display, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jump_walk_diagram(
    const datamunge_geometry_LocateDisplay* trace, datamunge_plot_Diagram** out);

/** @brief Draw the mesh, recorded route between entered-face centroids and actual query.
 *  @param plot Borrowed target plot builder, normally an empty plot.
 *  @param trace Borrowed display data.
 *  @param max_records Optional quota on points, triangles and steps. Zero disables it.
 *  @return DATAMUNGE_OK or a shape, quota, visited-field, range, graphics or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_jump_walk_plot(&builder, &display, 10000);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jump_walk_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_LocateDisplay* trace, size_t max_records);

DATAMUNGE_C_END
#endif
