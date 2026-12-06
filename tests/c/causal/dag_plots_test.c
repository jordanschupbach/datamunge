/** @file dag_plots_test.c
 *  @brief The native adjustment diagram's colors, path text and error precedence. */
#include <datamunge/causal/dag_plots.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <string.h>

/** @brief Draws a confounded graph twice, before and after adjustment. */
static void check_diagram(const datamunge_causal_DAG* graph, const datamunge_plot_DiagramPoint* positions,
                          const datamunge_text* labels) {
  const size_t adjustment[] = {0};
  for (size_t n = 0; n <= 1; ++n) {
    datamunge_plot_Diagram* diagram = NULL;
    CHECK_OK(datamunge_causal_dag_adjustment_diagram(graph, 1, 2, adjustment, n, positions, 4, labels, 4, &diagram));
    if (!diagram) continue;
    char* svg = NULL;
    size_t size = 0;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &size));
    CHECK(svg && size > 0 && strstr(svg, "rgb(37,99,235)"));
    CHECK(svg && strstr(svg, "rgb(203,213,225)"));
    CHECK(svg && strstr(svg, "A → Y   causal, open"));
    if (n == 0) {
      CHECK(svg && strstr(svg, "rgb(220,38,38)"));
      CHECK(svg && strstr(svg, "Adjusting for {}: not a valid backdoor adjustment"));
      CHECK(svg && strstr(svg, "A ← C &amp; Z → Y   backdoor, open"));
    } else {
      CHECK(svg && strstr(svg, "stroke-dasharray"));
      CHECK(svg && !strstr(svg, "rgb(220,38,38)"));
      CHECK(svg && strstr(svg, "Adjusting for {C &amp; Z}: valid backdoor adjustment"));
      CHECK(svg && strstr(svg, "A ← C &amp; Z → Y   backdoor, blocked"));
    }
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
  }
}

/** @brief Checks that a failure leaves the output untouched and keeps the original error order. */
static void check_error_precedence(const datamunge_causal_DAG* graph, const datamunge_plot_DiagramPoint* positions) {
  const size_t duplicate[] = {0, 0}, bad[] = {4};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_plot_Diagram_create(64, 1100, &diagram));
  datamunge_plot_Diagram* unchanged = diagram;
  CHECK_STATUS(datamunge_causal_dag_adjustment_diagram(graph, 4, 2, NULL, 0, positions, 3, NULL, 0, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dag_adjustment_diagram: one position (and label) per node");
  CHECK_STATUS(datamunge_causal_dag_adjustment_diagram(graph, 1, 2, bad, 1, positions, 4, NULL, 0, &diagram),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "dag_paths: conditioning node out of range");
  CHECK_STATUS(datamunge_causal_dag_adjustment_diagram(graph, 1, 2, duplicate, 2, positions, 4, NULL, 0, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: invalid conditioning set");
  const datamunge_plot_DiagramPoint invalid[] = {{0, 0}, {0, 0}, {6, 0}, {0, 12}};
  CHECK_STATUS(datamunge_causal_dag_adjustment_diagram(graph, 1, 2, duplicate, 2, invalid, 4, NULL, 0, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: edge nodes must have different centres");
  CHECK(diagram == unchanged);
  datamunge_plot_Diagram_free(unchanged);
}

int main(void) {
  const datamunge_causal_DagEdge edges[] = {{0, 1}, {0, 2}, {1, 2}, {2, 3}};
  const datamunge_plot_DiagramPoint positions[] = {{6, 4}, {0, 0}, {12, 0}, {12, -5}};
  const datamunge_text labels[] = {
      datamunge_text_of("C & Z"), datamunge_text_of("A"), datamunge_text_of("Y"), datamunge_text_of("D")};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(4, edges, 4, &graph));
  if (graph) {
    check_diagram(graph, positions, labels);
    check_error_precedence(graph, positions);
    datamunge_causal_DAG_free(graph);
  }
  return check_finish();
}
