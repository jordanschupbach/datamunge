#include <datamunge/algorithms/flow_diagram.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_FlowEdge edges[] = {
      {0, 1, 12.3456}, {0, 0, 9}, {1, 0, 2}, {0, 1, 0.000012345}};
  const datamunge_plot_DiagramPoint points[] = {{0, 0}, {8, 0}}, close[] = {{0, 0}, {0.1, 0}};
  const double                      flows[] = {1.234567, 99, 0, -0.0, 1e-5, 99, 0, 99};
  const size_t                      cut[] = {0}, duplicate[] = {0, 0};
  const datamunge_cvec_f64          flow    = {flows, 4, 2};
  datamunge_plot_Diagram*           diagram = NULL;
  CHECK_OK(datamunge_algorithms_plot_max_flow(
      2, edges, 4, 0, 1, 1.234567, flow, datamunge_cvec_sz_of(cut, 1), points, 2, &diagram));
  char*  svg    = NULL;
  size_t length = 0;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &length));
  CHECK(length > 0);
  CHECK_CONTAINS(svg, "e0: 1.235/12.35");
  CHECK_CONTAINS(svg, "e1: 0/9");
  CHECK_CONTAINS(svg, "e2: 1e-05/2");
  CHECK_CONTAINS(svg, "e3: 0/1.234e-05");
  CHECK_CONTAINS(svg, "s=0");
  CHECK_CONTAINS(svg, "t=1");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_plot_max_flow(
          2, edges, 4, 0, 1, 1, flow, datamunge_cvec_sz_of(duplicate, 2), points, 2, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flow diagram: invalid cut ids");
  CHECK(!diagram);
  CHECK_STATUS(
      datamunge_algorithms_plot_max_flow(
          2, edges, 4, 0, 1, 1, flow, datamunge_cvec_sz_of(cut, 1), close, 2, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(),
      "flow diagram: endpoints need finite separation and circle clearance");
  CHECK(!diagram);
  CHECK_OK(datamunge_algorithms_plot_max_flow(
      2,
      NULL,
      0,
      0,
      1,
      0,
      datamunge_cvec_f64_of(NULL, 0),
      datamunge_cvec_sz_of(NULL, 0),
      points,
      2,
      &diagram));
  datamunge_plot_Diagram_free(diagram);
  return check_finish();
}
