#include <datamunge/algorithms/johnson_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  size_t                                   count = 0;
  const datamunge_algorithms_WeightedEdge* edges = datamunge_algorithms_johnson_demo_edges(&count);
  CHECK(count == 3 && edges[1].u == 1 && edges[1].v == 2 && edges[1].weight == -2);
  datamunge_algorithms_WeightedEdge* path   = NULL;
  size_t                             length = 0;
  CHECK_OK(datamunge_algorithms_johnson_path_edges(5, true, 4, &path, &length));
  CHECK(length == 4 && path[0].u == 3 && path[0].v == 4 && path[3].weight == -1);
  datamunge_free(path);
  CHECK_STATUS(
      datamunge_algorithms_johnson_path_edges(5, false, 3, &path, &length), DATAMUNGE_LENGTH_ERROR);
  CHECK(!path && !length);
  CHECK_OK(datamunge_algorithms_johnson_path_edges(1, false, 0, &path, &length));
  CHECK(!path && !length);

  datamunge_algorithms_JohnsonTrace trace = {0};
  CHECK_OK(datamunge_algorithms_johnson_trace(
      3, edges, count, (datamunge_algorithms_JohnsonOptions){0}, &trace));
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_johnson_reweight_diagram(
      3, edges, count, trace.analysis.potentials, 3, trace.events, trace.event_count, 1, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Origin potential");
  CHECK_CONTAINS(svg, "Target potential");
  CHECK_CONTAINS(svg, "w = -2");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  CHECK_STATUS(
      datamunge_algorithms_johnson_reweight_diagram(
          3, edges, count, trace.analysis.potentials, 3, NULL, 0, 1, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!diagram);
  CHECK_STATUS(
      datamunge_algorithms_johnson_reweight_diagram(
          3,
          edges,
          count,
          trace.analysis.potentials,
          3,
          trace.events,
          trace.event_count,
          3,
          &diagram),
      DATAMUNGE_OUT_OF_RANGE);
  datamunge_algorithms_JohnsonTrace_free(&trace);
  return check_finish();
}
