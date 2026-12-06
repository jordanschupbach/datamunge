/** @file jarvis_analysis.h
 *  @brief Jarvis demo and control clouds, and graphics of recorded hull work.
 *  C++: datamunge/geometry/jarvis_analysis.hpp. */
#ifndef DATAMUNGE_GEOMETRY_JARVIS_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_JARVIS_ANALYSIS_H

#include <datamunge/geometry/graham_analysis.h>
#include <datamunge/geometry/jarvis_march.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Copy the original twenty-point Jarvis fixture in its historical order.
 *  @param out Storage for DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS records.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_Point2D points[DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS];
 *  datamunge_geometry_jarvis_demo_points(points);
 *  @endcode */
DATAMUNGE_C_API void datamunge_geometry_jarvis_demo_points(datamunge_geometry_Point2D* out);

/** @brief Make a deterministic square-with-interior or all-boundary parabola fixture.
 *  @param count Number of points, from 4 through 2^26.
 *  @param all_on_hull True selects the parabola, so all points are vertices.
 *  @param max_points Optional point budget. Zero disables the budget.
 *  @param out Receives owned complete points on success. Release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_Point2D* points = NULL;
 *  if (datamunge_geometry_jarvis_control_points(8, false, 0, &points) == DATAMUNGE_OK)
 *    datamunge_free(points);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jarvis_control_points(
    size_t count, bool all_on_hull, size_t max_points, datamunge_geometry_Point2D** out);

/** @brief Draw the three operands and outcome of one actual orientation test.
 *  @param sorted Borrowed packed records in the byte layout of datamunge_geometry_HullIndexedPoint.
 *  @param count Number of sorted records.
 *  @param event Borrowed Test event from the trace. NULL represents an absent event.
 *  @param out Receives the owned diagram on success. Release with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or an event, index, finite-value or graphics error.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Diagram* diagram = NULL;
 *  if (datamunge_geometry_jarvis_candidate_diagram(trace.sorted, trace.sorted_count,
 *      trace.events + 1, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jarvis_candidate_diagram(
    const void* sorted, size_t count, const datamunge_geometry_JarvisEvent* event,
    datamunge_plot_Diagram** out);

/** @brief Draw a supplied Jarvis hull on equal coordinate scales.
 *  @param plot Borrowed plot builder.
 *  @param points Original point cloud.
 *  @param count Size of the original point cloud.
 *  @param hull Borrowed hull coordinates from the existing analysis.
 *  @param indices Original point identities, one per hull coordinate.
 *  @param hull_count Number of hull coordinates.
 *  @param index_count Number of supplied identities.
 *  @param max_points Optional display quota. Zero disables the quota.
 *  @return DATAMUNGE_OK or an extent, source binding, range or graphics error.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_jarvis_hull_plot(&builder, points, count,
 *      trace.hull, trace.input_indices, trace.hull_count, trace.hull_count, 10000);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_jarvis_hull_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_Point2D* points, size_t count,
    const datamunge_geometry_Point2D* hull, const size_t* indices, size_t hull_count,
    size_t index_count, size_t max_points);

DATAMUNGE_C_END
#endif
