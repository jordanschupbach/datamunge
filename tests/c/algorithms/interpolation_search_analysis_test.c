#include <datamunge/algorithms/interpolation_search_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  int values[10];
  datamunge_algorithms_interpolation_example_values(true, values);
  CHECK(values[0] == 1 && values[8] == 9 && values[9] == 1000);
  datamunge_algorithms_interpolation_example_values(false, values);
  CHECK(values[1] == 3 && values[9] == 19);
  int* control = NULL;
  CHECK_STATUS(
      datamunge_algorithms_interpolation_adversary(8, 7, &control), DATAMUNGE_LENGTH_ERROR);
  CHECK(!control);
  CHECK_OK(datamunge_algorithms_interpolation_adversary(8, 8, &control));
  CHECK(control[0] == 0 && control[6] == 0 && control[7] == 8);
  datamunge_algorithms_InterpolationSearchTrace trace = {0};
  CHECK_OK(datamunge_algorithms_interpolation_search_trace(
      control, 8, 1, (datamunge_algorithms_InterpolationSearchOptions){0}, &trace));
  CHECK(trace.probe_count == 7);
  datamunge_algorithms_InterpolationSearchTrace_free(&trace);
  datamunge_free(control);

  CHECK_OK(datamunge_algorithms_interpolation_search_trace(
      values, 10, 13, (datamunge_algorithms_InterpolationSearchOptions){0}, &trace));
  CHECK(trace.probe_count == 1 && trace.probes[0].position == 6);
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_interpolation_probe_diagram(trace.probes, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Exact floor offset 6");
  CHECK_CONTAINS(svg, "numerator 12");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_interpolation_probe_diagram(NULL, &diagram), DATAMUNGE_OUT_OF_RANGE);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(
      datamunge_algorithms_interpolation_secant_plot(values, 10, 13, NULL, 9, &builder),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(builder.vt->series_count(builder.self) == 0);
  CHECK_OK(
      datamunge_algorithms_interpolation_secant_plot(values, 10, 13, trace.probes, 10, &builder));
  CHECK(builder.vt->series_count(builder.self) == 3);
  datamunge_plot_DataSeriesView point;
  builder.vt->series_at(builder.self, 2, &point);
  CHECK(point.kind == DATAMUNGE_PLOT_KIND_SCATTER && point.x[0] == 6 && point.y[0] == 13);
  values[5] = INT_MAX;
  CHECK_STATUS(
      datamunge_algorithms_interpolation_secant_plot(values, 10, 13, trace.probes, 10, &builder),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(builder.vt->series_count(builder.self) == 3);
  datamunge_plot_RPlot_free(plot);
  datamunge_algorithms_InterpolationSearchTrace_free(&trace);
  return check_finish();
}
