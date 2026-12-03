/** @file tree_diagram_test.c
 *  @brief Decision-tree diagrams: number text, validation and the drawn structure. */
#include <datamunge/plot/tree_diagram.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

static int count(const char* s, const char* needle) {
  int n = 0;
  for (const char* p = strstr(s, needle); p; p = strstr(p + 1, needle)) ++n;
  return n;
}

static void number(double v, int sig, const char* expected) {
  char* text = NULL;
  CHECK_OK(datamunge_plot_tree_diagram_number(v, sig, &text));
  CHECK_STR(text, expected);
  datamunge_free(text);
}

int main(void) {
  char* text = NULL;
  const datamunge_plot_RGB* pal = NULL;
  datamunge_plot_Diagram* d = NULL;
  char* svg = NULL;
  size_t n = 0;

  number(2.45, 4, "2.45");
  number(1.529433, 4, "1.529");
  number(123456.0, 4, "1.235e+05");
  number(-0.0, 4, "0");
  number(100.0, 1, "1e+02"); /* three significant digits in "100" */
  number(1e-7, 4, "1e-07");
  CHECK_STATUS(datamunge_plot_tree_diagram_number(NAN, 4, &text), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree_diagram_number: value must be finite");
  CHECK_STATUS(datamunge_plot_tree_diagram_number(1, 0, &text), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree_diagram_number: need at least one significant digit");
  CHECK(datamunge_plot_tree_diagram_palette(&pal) == 6 && pal != NULL);

  {
    datamunge_plot_TreeDiagramNode t[3] = {DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT, DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT,
                                           DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT};
    const size_t kids[2] = {1, 2}, twice[2] = {1, 1};
    const datamunge_text branches[2] = {{"\xe2\x89\xa4 3.5", 5}, {"> 3.5", 5}};
    const double s0[2] = {3, 3}, s1[2] = {3, 0}, s2[2] = {0, 3}, bad[1] = {-1};
    const datamunge_text legend[2] = {{"A", 1}, {"B", 1}};
    datamunge_plot_TreeDiagramOptions o = datamunge_plot_TreeDiagramOptions_default();
    CHECK(o.font_size == 19 && o.node_width == 3 && o.max_width == 1100 && o.max_nodes == 255);
    t[0].heading = T("x");
    t[0].detail = T("n = 6");
    t[0].children = kids;
    t[0].n_children = 2;
    t[0].branch_labels = branches;
    t[0].n_branch_labels = 2;
    t[0].shares = s0;
    t[0].n_shares = 2;
    t[1].heading = T("A");
    t[1].shares = s1;
    t[1].n_shares = 2;
    t[2].heading = T("B");
    t[2].shares = s2;
    t[2].n_shares = 2;
    o.legend = legend;
    o.n_legend = 2;
    o.title = T("Tree");

    CHECK_STATUS(datamunge_plot_tree_diagram(t, 0, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: no nodes");
    o.max_nodes = 2;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "tree_diagram: more nodes than max_nodes");
    o.max_nodes = 0;
    o.font_size = 0;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: sizes must be finite and positive");
    o.font_size = 19;
    t[0].children = twice;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: children must be distinct non-root nodes");
    t[0].children = kids;
    t[0].n_children = 1;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: branch_labels must be empty or one per child");
    t[0].n_branch_labels = 0;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: every node must be reachable from node 0");
    t[0].n_children = 2;
    t[0].n_branch_labels = 2;
    t[2].shares = bad;
    t[2].n_shares = 1;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "tree_diagram: shares must be finite and nonnegative");
    t[2].shares = s2;
    t[2].n_shares = 2;
    o.max_width = INFINITY;
    CHECK_STATUS(datamunge_plot_tree_diagram(t, 3, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram: sizes must be positive and finite");
    o.max_width = 1100;

    CHECK_OK(datamunge_plot_tree_diagram(t, 3, &o, &d));
    /* legend: 2 swatches + 2 names; title; 3 boxes; bars: root 2 parts + outline, leaves 1 + outline
     * each; 2 links; 2 branch labels */
    CHECK(datamunge_plot_Diagram_item_count(d) == 4 + 1 + 3 + 3 + 2 + 2 + 2 + 2);
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK_CONTAINS(svg, ">&gt; 3.5</text>");
    CHECK_CONTAINS(svg, ">n = 6</text>");
    CHECK(count(svg, "<polyline") == 2);
    CHECK(count(svg, "<rect x=") == 3 + 2); /* boxes and the branch-label backings */
    datamunge_free(svg);
    datamunge_plot_Diagram_free(d);
  }
  return check_finish();
}
