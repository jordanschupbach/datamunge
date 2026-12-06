/** @file icp_analysis_test.c
 *  @brief Native ICP fixture, checked pose application and recorded alignment graphics. */
#include "../check.h"
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/icp_analysis.h>
#include <float.h>

int main(void) {
  datamunge_geometry_Point2D example[DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS];
  datamunge_geometry_icp_example_source(example);
  CHECK(example[0].x == 0 && example[0].y == .2);
  CHECK_NEAR(example[24].x, 12 + .3 * sin(8), 1e-15);
  CHECK_NEAR(example[24].y, 12 + .2 * cos(16), 1e-15);

  const datamunge_geometry_Point2D source = {0, 0}, shift = {3, 4};
  datamunge_geometry_Point2D* target = NULL;
  CHECK_OK(datamunge_geometry_icp_transform_points(&source, 1, .1, shift, &target));
  CHECK(target && target[0].x == 3 && target[0].y == 4);
  datamunge_geometry_IcpTrace trace = {0};
  CHECK_OK(datamunge_geometry_icp_trace(&source, 1, target, 1, 1, 0, NULL, &trace));
  CHECK(trace.step_count == 1 && trace.run.aligned_count == 1);
  if (trace.step_count == 1) {
    const datamunge_geometry_IcpStep* step = trace.steps;
    datamunge_geometry_IcpStepView view = {step->target_indices, 1, 1, 1, 1, 1, step->pre_rmse,
        step->post_fixed_rmse, step->post_nearest_rmse, step->incremental_angle, step->incremental_translation};
    datamunge_plot_Diagram* diagram = NULL;
    CHECK_OK(datamunge_geometry_icp_step_diagram(&view, 1, &diagram));
    CHECK(datamunge_plot_Diagram_item_count(diagram) == 7);
    char* svg = NULL;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
    CHECK_CONTAINS(svg, "RMSE 5");
    CHECK_CONTAINS(svg, "shift (3, 4)");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
    diagram = NULL;
    view.post_fixed_rmse = -1;
    CHECK_STATUS(datamunge_geometry_icp_step_diagram(&view, 1, &diagram), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ICP diagram error domain");
    const size_t bad_target = 1;
    view.target_indices = &bad_target;
    CHECK_STATUS(datamunge_geometry_icp_step_diagram(&view, 1, &diagram), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ICP diagram target index");
    CHECK_STATUS(datamunge_geometry_icp_step_diagram(NULL, 1, &diagram), DATAMUNGE_OUT_OF_RANGE);
    CHECK(diagram == NULL);
  }
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_geometry_icp_alignment_plot(&builder, &source, 1, target, 1, &trace.run));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 3);
  CHECK_STATUS(datamunge_geometry_icp_alignment_plot(
      &builder, &source, 0, target, 1, &trace.run), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
  datamunge_geometry_IcpTrace_free(&trace);

  const datamunge_geometry_Point2D huge = {DBL_MAX, DBL_MAX};
  datamunge_geometry_Point2D* original = target;
  CHECK_STATUS(datamunge_geometry_icp_transform_points(
      &huge, 1, 0, huge, &target), DATAMUNGE_OVERFLOW);
  CHECK(target == original);
  datamunge_free(target);
  CHECK_OK(datamunge_geometry_icp_transform_points(NULL, 0, 0, shift, &target));
  CHECK(target == NULL);
  return check_finish();
}
