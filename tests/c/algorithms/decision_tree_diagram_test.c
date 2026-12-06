#include <datamunge/algorithms/decision_tree_diagram.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DecisionTreeNode nodes[] = {
      {.feature = 0, .child_count = 2},
      {.leaf = true, .prediction = -1},
      {.leaf = true, .prediction = 1}};
  int                                     values[]   = {-2, 0};
  int                                     children[] = {1, 2};
  const datamunge_algorithms_DecisionTree tree       = {nodes, 3, values, children, 2};
  const double                            inputs[]   = {-2.5, 0, 9, NAN};
  const datamunge_cvec_f64                rows[]     = {
      datamunge_cvec_f64_of(inputs, 1),
      datamunge_cvec_f64_of(inputs + 1, 1),
      datamunge_cvec_f64_of(inputs + 2, 1),
      datamunge_cvec_f64_of(inputs + 3, 1)};
  const int            labels[]   = {-1, 1, -1, 1};
  const datamunge_text feature[]  = {datamunge_text_of("colour & shape")};
  const datamunge_text classes[]  = {datamunge_text_of("unused"), datamunge_text_of("yes")};
  const datamunge_text variants[] = {datamunge_text_of("green")};
  const datamunge_algorithms_TreeDiagramNames     category[] = {{variants, 1}};
  datamunge_algorithms_DecisionTreeDiagramOptions options    = {
      {feature, 1},
      {classes, 2},
      category,
      1,
      rows,
      4,
      labels,
      4,
      datamunge_text_of("Observed data"),
      3};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_plot_decision_tree(&tree, &options, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "colour &amp; shape?");
  CHECK_CONTAINS(svg, ">green<");
  CHECK_CONTAINS(svg, ">-2<");
  CHECK_CONTAINS(svg, "Observed data");
  CHECK_CONTAINS(svg, "n = 4 · H 1.000");
  CHECK_CONTAINS(svg, "n = 1 · H 0.000");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;

  options.max_nodes = 2;
  CHECK_STATUS(
      datamunge_algorithms_plot_decision_tree(&tree, &options, &diagram), DATAMUNGE_LENGTH_ERROR);
  CHECK(!diagram);
  options.max_nodes   = 3;
  options.label_count = 3;
  CHECK_STATUS(
      datamunge_algorithms_plot_decision_tree(&tree, &options, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "plot_decision_tree: rows and labels must have the same length");
  options.label_count = 4;
  children[1]         = 4;
  CHECK_STATUS(
      datamunge_algorithms_plot_decision_tree(&tree, &options, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_decision_tree: child index out of range");

  nodes[0] = (datamunge_algorithms_DecisionTreeNode){.threshold = 2.45, .left = 1, .right = 2};
  CHECK_OK(datamunge_algorithms_plot_decision_tree(&tree, NULL, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "≤ 2.45");
  CHECK_CONTAINS(svg, "&gt; 2.45");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  return check_finish();
}
