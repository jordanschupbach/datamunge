#include <datamunge/algorithms/inverse_iteration_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

typedef struct {
  size_t calls;
  bool   invalid;
} Samples;

static datamunge_algorithms_InverseResidualPoint
read_point(const void* context, size_t series, size_t step) {
  Samples* samples = (Samples*)context;
  ++samples->calls;
  return (datamunge_algorithms_InverseResidualPoint){step + samples->invalid,
                                                     series ? 1
                                                     : step ? 0
                                                            : 100};
}

static void transition(void) {
  double original[9], control[9];
  datamunge_algorithms_inverse_iteration_fixture(true, original);
  datamunge_algorithms_inverse_iteration_fixture(false, control);
  CHECK_NEAR(control[0], (4.0 * 2 + 4.0 * 5 + 9) / 9, 1e-14);
  CHECK(original[0] != control[0] && fabs(control[1] - control[3]) < 1e-14);

  const double source[] = {0.5, 99, 0.2}, target[] = {0.2, 0.5};
  const datamunge_algorithms_InverseTransitionState a       = {0, {source, 2, 2}, 1, 1};
  const datamunge_algorithms_InverseTransitionState b       = {1, {target, 2, 1}, 2.125, .175};
  datamunge_plot_Diagram*                           diagram = NULL;
  CHECK_OK(datamunge_algorithms_inverse_iteration_diagram(&a, &b, 1, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "0.5000, 0.2000");
  CHECK_CONTAINS(svg, "Rayleigh 2.125000");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration_diagram(NULL, NULL, 2, &diagram),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration_diagram(&a, &b, 2, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!diagram);
}

static void residual_plot(void) {
  const datamunge_text  labels[]  = {datamunge_text_of("trace A"), datamunge_text_of("trace B")};
  const size_t          lengths[] = {2, 1};
  Samples               samples   = {0};
  datamunge_plot_RPlot* plot      = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration_residual_plot(
          lengths, 2, labels, 2, 1e-7, 2, read_point, &samples, &builder),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!samples.calls && builder.vt->series_count(builder.self) == 0);
  samples.invalid = true;
  CHECK_STATUS(
      datamunge_algorithms_inverse_iteration_residual_plot(
          lengths, 2, labels, 2, 1e-7, 3, read_point, &samples, &builder),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(samples.calls == 1 && builder.vt->series_count(builder.self) == 0);

  samples = (Samples){0};
  CHECK_OK(datamunge_algorithms_inverse_iteration_residual_plot(
      lengths, 2, labels, 2, 1e-7, 3, read_point, &samples, &builder));
  CHECK(samples.calls == 3 && builder.vt->series_count(builder.self) == 4);
  datamunge_plot_DataSeriesView series;
  builder.vt->series_at(builder.self, 0, &series);
  CHECK(
      series.kind == DATAMUNGE_PLOT_KIND_LINE && series.x[1] == 1 && series.y[0] == 2 &&
      series.y[1] == -7);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  transition();
  residual_plot();
  return check_finish();
}
