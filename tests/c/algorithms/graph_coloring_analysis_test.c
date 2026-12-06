#include <datamunge/algorithms/graph_coloring.h>
#include <datamunge/algorithms/graph_coloring_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ColoringGraph graph = {0};
  CHECK_OK(datamunge_algorithms_coloring_cycle(5, 5, &graph));
  CHECK(graph.vertices == 5 && graph.edge_count == 5 && graph.edges[8] == 4 && graph.edges[9] == 0);
  datamunge_algorithms_ColoringGraph_free(&graph);
  CHECK_STATUS(datamunge_algorithms_coloring_complete(4, 5, &graph), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_coloring_complete(0, 0, &graph));
  CHECK(graph.vertices == 0 && graph.edge_count == 0);
  datamunge_algorithms_ColoringGraph_free(&graph);

  for (int paired = 0; paired <= 1; ++paired) {
    CHECK_OK(datamunge_algorithms_coloring_crown(3, paired, 6, &graph));
    CHECK(graph.edge_count == 6 && graph.edges[0] == 0 && graph.edges[1] == (paired ? 3u : 4u));
    size_t* labels = NULL;
    size_t  count  = 0;
    CHECK_OK(datamunge_algorithms_coloring_crown_witness(3, paired, &labels, &count));
    CHECK(count == 6 && labels[0] == 0 && labels[1] == (paired ? 1u : 0u));
    CHECK(datamunge_algorithms_is_proper_coloring(
        graph.vertices, graph.edges, graph.edge_count, labels, count));
    datamunge_plot_Diagram* diagram = NULL;
    const char              title[] = {'C', '&', 'A'};
    CHECK_OK(datamunge_algorithms_coloring_diagram(
        graph.vertices,
        graph.edges,
        graph.edge_count,
        labels,
        count,
        datamunge_text_n(title, sizeof title),
        &diagram));
    char* svg = NULL;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
    CHECK_CONTAINS(svg, "C&amp;A");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
    diagram        = NULL;
    graph.edges[1] = graph.vertices;
    CHECK_STATUS(
        datamunge_algorithms_coloring_diagram(
            graph.vertices,
            graph.edges,
            graph.edge_count,
            labels,
            count,
            datamunge_text_n(title, sizeof title),
            &diagram),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK(!diagram);
    datamunge_free(labels);
    datamunge_algorithms_ColoringGraph_free(&graph);
  }
  return check_finish();
}
