#include <datamunge/algorithms/itp_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

typedef struct {
  size_t calls;
  bool   bad;
} Samples;

static datamunge_algorithms_ItpComparisonPoint
read(const void* context, bool bisection, size_t index) {
  Samples* samples = (Samples*)context;
  ++samples->calls;
  if (samples->bad && bisection)
    return (datamunge_algorithms_ItpComparisonPoint){1, 1, 0};
  return (datamunge_algorithms_ItpComparisonPoint){0, 2, index ? 0 : bisection ? -10 : .01};
}

int main(void) {
  datamunge_algorithms_ItpStep step = {
      .projected         = true,
      .lower             = 0,
      .upper             = 2,
      .x                 = 1.25,
      .f_x               = .5,
      .midpoint          = 1,
      .interpolated      = 1.4,
      .truncated         = 1.3,
      .delta             = .1,
      .projection_radius = .25};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_itp_stage_diagram(&step, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Interpolate: 1.4");
  CHECK_CONTAINS(svg, "Evaluate: 1.25");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram        = NULL;
  step.projected = false;
  CHECK_STATUS(datamunge_algorithms_itp_stage_diagram(&step, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_itp_stage_diagram(NULL, &diagram), DATAMUNGE_OUT_OF_RANGE);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  Samples                    samples = {0};
  CHECK_STATUS(
      datamunge_algorithms_itp_bisection_plot(2, 4, 1, 3, true, 1e-8, 2, read, &samples, &builder),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_algorithms_itp_bisection_plot(2, 5, 1, 3, true, 1e-8, 3, read, &samples, &builder),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(samples.calls == 0 && builder.vt->series_count(builder.self) == 0);
  samples.bad = true;
  CHECK_STATUS(
      datamunge_algorithms_itp_bisection_plot(2, 4, 1, 3, true, 1e-8, 3, read, &samples, &builder),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(samples.calls == 3 && builder.vt->series_count(builder.self) == 0);
  samples = (Samples){0};
  CHECK_OK(
      datamunge_algorithms_itp_bisection_plot(2, 4, 1, 3, true, 1e-8, 3, read, &samples, &builder));
  CHECK(samples.calls == 3 && builder.vt->series_count(builder.self) == 4);
  datamunge_plot_DataSeriesView series;
  builder.vt->series_at(builder.self, 0, &series);
  CHECK(series.kind == DATAMUNGE_PLOT_KIND_LINE && series.x[0] == 3 && series.x[1] == 4);
  CHECK_NEAR(series.y[0], -2, 1e-15);
  CHECK_NEAR(series.y[1], -8, 1e-15);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
