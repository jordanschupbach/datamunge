/** @file icp_analysis.h
 *  @brief Native ICP fixtures, checked rigid poses and actual-step graphics.
 *  C++: datamunge/geometry/icp_analysis.hpp. */
#ifndef DATAMUNGE_GEOMETRY_ICP_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_ICP_ANALYSIS_H

#include <datamunge/geometry/icp.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Number of points in the original five-by-five example. */
#define DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS 25

/** @brief Copy the deterministic perturbed grid in its original order.
 *  @param out Storage for DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS records.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_Point2D source[DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS];
 *  datamunge_geometry_icp_example_source(source);
 *  @endcode */
DATAMUNGE_C_API void datamunge_geometry_icp_example_source(datamunge_geometry_Point2D* out);

/** @brief Apply a finite planar rotation and translation to borrowed finite points.
 *  @param points Borrowed coordinates, which may be NULL for zero count.
 *  @param count Number of input coordinates.
 *  @param angle Rotation in radians.
 *  @param translation Translation after rotation.
 *  @param out Receives an owned array on success. Release with datamunge_free().
 *  @return DATAMUNGE_OK or an input, range or allocation error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_Point2D p = {1, 2};
 *  datamunge_geometry_Point2D* moved = NULL;
 *  if (datamunge_geometry_icp_transform_points(&p, 1, 0, (datamunge_geometry_Point2D){3, 4}, &moved) == DATAMUNGE_OK)
 *    datamunge_free(moved);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_icp_transform_points(
    const datamunge_geometry_Point2D* points, size_t count, double angle,
    datamunge_geometry_Point2D translation, datamunge_geometry_Point2D** out);

/** @brief Display the original source, target and final working coordinates.
 *  @param plot Borrowed plot builder.
 *  @param source Borrowed original source coordinates.
 *  @param source_count Number of source points.
 *  @param target Borrowed target coordinates.
 *  @param target_count Number of target points.
 *  @param run Borrowed actual final state with source_count aligned points.
 *  @return DATAMUNGE_OK or a shape, input, graphics or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_icp_alignment_plot(&builder, source, source_count, target, target_count, &run);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_icp_alignment_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_Point2D* source, size_t source_count,
    const datamunge_geometry_Point2D* target, size_t target_count, const datamunge_geometry_IcpRun* run);

/** @brief Borrow the matches and display values of a captured update.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_IcpStepView view = {0};
 *  view.target_indices = trace.steps[0].target_indices;
 *  @endcode
 *  @see datamunge_geometry_icp_step_diagram() */
typedef struct datamunge_geometry_IcpStepView {
  const size_t* target_indices; /**< Recorded target match per point. */
  size_t source_count; /**< Number of points in the trace's original source. */
  size_t target_count; /**< Number of points in the trace's target. */
  size_t before_count; /**< Number of recorded pre-update points. */
  size_t after_count; /**< Number of recorded post-update points. */
  size_t match_count; /**< Number of initialized target indices. */
  double pre_rmse; /**< RMSE before the update. */
  double post_fixed_rmse; /**< RMSE after the update against the original matches. */
  double post_nearest_rmse; /**< RMSE after the update against new nearest targets. */
  double incremental_angle; /**< Angle of the captured update. */
  datamunge_geometry_Point2D incremental_translation; /**< Shift of the captured update. */
} datamunge_geometry_IcpStepView;

/** @brief Draw an actual captured step's matching and pose update.
 *  @param view Borrowed step display information. NULL represents an absent step.
 *  @param max_points Optional display quota. Zero disables it.
 *  @param out Receives an owned diagram on success. Release with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or a step, quota, index, numeric or graphics error.
 *  @par Example
 *  @code{.c}
 *  const size_t match = 0;
 *  datamunge_geometry_IcpStepView step = {&match, 1, 1, 1, 1, 1, 5, 0, 0, 0, {3, 4}};
 *  datamunge_plot_Diagram* diagram = NULL;
 *  if (datamunge_geometry_icp_step_diagram(&step, 12, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_geometry_icp_step_diagram(
    const datamunge_geometry_IcpStepView* view, size_t max_points, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
