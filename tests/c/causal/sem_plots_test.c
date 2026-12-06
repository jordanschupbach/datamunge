/** @file sem_plots_test.c
 *  @brief Renders both scales of a native structural equation diagram. */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/sem_plots.h>

#include "../check.h"
#include <string.h>

int main(void) {
  const datamunge_causal_DagEdge edges[] = {{0, 1}, {0, 2}, {1, 2}};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(3, edges, 3, &graph));
  if (!graph) return check_finish();
  const double b[] = {0,0,0, 2,0,0, 1,-2,0}, a[] = {0,0,0}, v[] = {1,1,1};
  const datamunge_causal_LinearSEM model = {graph, datamunge_cmat_f64_of(b, 3, 3),
      datamunge_cvec_f64_of(a, 3), datamunge_cvec_f64_of(v, 3)};
  const datamunge_plot_DiagramPoint positions[] = {{0,0}, {5,4}, {10,0}};
  const datamunge_text names[] = {
      datamunge_text_of("X"), datamunge_text_of("M"), datamunge_text_of("Y & Z")};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(datamunge_causal_plot_sem_path(&model, positions, 3, names, 2, true, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_sem_path: one position and one name per variable");
  CHECK(diagram == NULL);
  for (int standardized = 0; standardized <= 1; ++standardized) {
    CHECK_OK(datamunge_causal_plot_sem_path(&model, positions, 3, names, 3, standardized != 0, &diagram));
    if (!diagram) continue;
    char* svg = NULL;
    size_t size = 0;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &size));
    CHECK(svg && size > 0 && strstr(svg, "Y &amp; Z"));
    CHECK(svg && strstr(svg, "rgb(37,99,235)") && strstr(svg, "rgb(220,38,38)"));
    if (standardized) {
      CHECK(svg && strstr(svg, "1 − R² = 0.20"));
      CHECK(svg && strstr(svg, "1 − R² = 0.07"));
    } else {
      CHECK(svg && strstr(svg, "residual var 1.00"));
      CHECK(svg && strstr(svg, ">-2.00</text>"));
    }
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
    diagram = NULL;
  }
  datamunge_causal_DAG_free(graph);
  return check_finish();
}
