/** @file jarvis_analysis_test.c
 *  @brief Native Jarvis fixtures, recorded candidate labels and hull plot validation. */
#include "../check.h"
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/geometry.h>
#include <datamunge/geometry/jarvis_analysis.h>

int main(void) {
  datamunge_geometry_Point2D demo[DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS];
  datamunge_geometry_jarvis_demo_points(demo);
  const size_t count = sizeof demo / sizeof demo[0];
  CHECK(demo[0].x == 0 && demo[0].y == 0 && demo[19].x == 13 && demo[19].y == 11);
  datamunge_geometry_JarvisTrace trace = {0};
  CHECK_OK(datamunge_geometry_jarvis_march_run(demo, count, NULL, 1, &trace));
  CHECK(trace.hull_count == 8 && trace.work.orientation_tests == 144);
  CHECK(trace.event_count > 1);
  if (trace.event_count > 1) {
    datamunge_plot_Diagram* diagram = NULL;
    CHECK_OK(datamunge_geometry_jarvis_candidate_diagram(trace.sorted, trace.sorted_count, trace.events + 1, &diagram));
    CHECK(datamunge_plot_Diagram_item_count(diagram) == 7);
    char* svg = NULL;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
    CHECK_CONTAINS(svg, "Exact turn");
    CHECK_CONTAINS(svg, "Incumbent");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
    diagram = NULL;
    CHECK_STATUS(datamunge_geometry_jarvis_candidate_diagram(
        trace.sorted, trace.sorted_count, NULL, &diagram), DATAMUNGE_OUT_OF_RANGE);
    datamunge_geometry_JarvisEvent bad = trace.events[1];
    bad.after = trace.sorted_count;
    CHECK_STATUS(datamunge_geometry_jarvis_candidate_diagram(
        trace.sorted, trace.sorted_count, &bad, &diagram), DATAMUNGE_INVALID_ARGUMENT);
    CHECK(diagram == NULL);
  }

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_geometry_jarvis_hull_plot(&builder, demo, count, trace.hull,
      trace.input_indices, trace.hull_count, trace.hull_count, 19), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_geometry_jarvis_hull_plot(&builder, demo, count, trace.hull,
      trace.input_indices, trace.hull_count, trace.hull_count, 20));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 3);
  CHECK_CONTAINS(view.title.data, "actual strict hull");
  if (trace.hull_count) {
    trace.input_indices[0] = count;
    CHECK_STATUS(datamunge_geometry_jarvis_hull_plot(&builder, demo, count, trace.hull,
        trace.input_indices, trace.hull_count, trace.hull_count, 20), DATAMUNGE_INVALID_ARGUMENT);
  }
  datamunge_plot_RPlot_free(plot);
  datamunge_geometry_JarvisTrace_free(&trace);

  for (int full = 0; full < 2; ++full) {
    datamunge_geometry_Point2D* points = NULL;
    CHECK_OK(datamunge_geometry_jarvis_control_points(8, full != 0, 8, &points));
    CHECK_OK(datamunge_geometry_jarvis_march_run(points, 8, NULL, 0, &trace));
    CHECK(trace.hull_count == (full ? 8u : 4u));
    datamunge_geometry_JarvisTrace_free(&trace);
    datamunge_free(points);
  }
  datamunge_geometry_Point2D* none = NULL;
  CHECK_STATUS(datamunge_geometry_jarvis_control_points(3, true, 0, &none), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_jarvis_control_points(8, false, 7, &none), DATAMUNGE_LENGTH_ERROR);
  CHECK(none == NULL);
  return check_finish();
}
