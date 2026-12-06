/** @file tree_plots_test.c
 *  @brief Native rule traversal, tree diagrams and partition plots.
 */
#include "../check.h"

#include <datamunge/stats/tree_plots.h>

/** @brief Checks repeated-predictor bounds, path order, and rule statistics. */
static void paths_and_rules(datamunge_stats_TreePlotView tree) {
  const double values[] = {2, 2};
  datamunge_stats_TreeDecisionPath path = {0};
  CHECK_OK(datamunge_stats_tree_decision_path(tree, datamunge_cvec_f64_of(values, 2), &path));
  CHECK(path.count == 3 && path.leaf == 3);
  if (path.condition_count == 2) {
    CHECK_STR(path.conditions[0].data, "x > 1");
    CHECK_STR(path.conditions[1].data, "x ≤ 3");
  }
  CHECK_STR(path.rule.data, "1 < x ≤ 3 → 6");
  datamunge_stats_TreeDecisionPath_clear(&path);
  CHECK(!path.nodes && !path.rule.data);
  datamunge_stats_TreeRules rules = {0};
  CHECK_OK(datamunge_stats_tree_rules(tree, &rules));
  CHECK(rules.count == 3);
  if (rules.count == 3) {
    CHECK(rules.rows[0].leaf == 1 && rules.rows[1].leaf == 3 && rules.rows[2].leaf == 4);
    CHECK_STR(rules.rows[2].condition.data, "x > 3");
    CHECK_STR(rules.rows[1].outcome.data, "6");
    CHECK_NEAR(rules.rows[1].spread, 2, 1e-14);
  }
  datamunge_stats_TreeRules_clear(&rules);
}

/** @brief Checks the native plot scene, rule table, step subtitle and editable diagram. */
static void figures(datamunge_stats_TreePlotView tree) {
  const double xv[] = {0, 7, 2, 7, 4}, yv[] = {5, 1, 2}, rv[] = {4, 6, 9};
  const datamunge_cvec_f64 x = {xv, 3, 2}, y = datamunge_cvec_f64_of(yv, 3);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_plot_tree_partition(&builder, tree, x, y, datamunge_cvec_f64_of(rv, 3), NULL));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series == 10);
    CHECK_STR(view.subtitle.data, "3 leaves; prediction from 4.00 to 9.00; darker: larger");
  }
  datamunge_plot_RPlot_free(plot);
  plot = NULL;

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    const datamunge_text label = datamunge_text_of("Fit");
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_plot_tree_steps(&builder, &tree, 1, &label, 0, x, y,
        datamunge_cvec_f64_of(NULL, 0), label, label));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series == 2);
    CHECK_STR(view.subtitle.data, "Fit: 3 steps, jumps at 1, 3");
  }
  datamunge_plot_RPlot_free(plot);
  plot = NULL;

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_plot_tree_rules(&builder, tree, datamunge_text_of("")));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK_STR(view.subtitle.data, "3 leaves covering 9 training rows");
  }
  datamunge_plot_RPlot_free(plot);

  const double observation[] = {2, 2};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_stats_plot_tree_path(tree, datamunge_cvec_f64_of(observation, 2), datamunge_text_of(""), &diagram));
  CHECK(diagram != NULL);
  datamunge_plot_Diagram_free(diagram);
}

/** @brief Checks malformed nodes, cycles, and one-class leaf purity. */
static void invalid_and_classified(void) {
  datamunge_stats_BinaryTreeNode stump[3];
  datamunge_stats_stump_tree_nodes(0, .5, -1, stump);
  CHECK(stump[2].leaf && stump[2].value == 1 && stump[2].depth == 1);
  const datamunge_text x = datamunge_text_of("x");
  const datamunge_text classes[] = {datamunge_text_of("neg"), datamunge_text_of("pos")};
  double counts[] = {1, 3};
  stump[2].class_counts = counts;
  stump[2].class_count = 2;
  const datamunge_stats_TreePlotView tree = {stump, 3, &x, 1, classes, 2};
  datamunge_stats_TreeRules rules = {0};
  CHECK_OK(datamunge_stats_tree_rules(tree, &rules));
  if (rules.count == 2) {
    CHECK_STR(rules.rows[1].outcome.data, "pos");
    CHECK_NEAR(rules.rows[1].spread, .75, 1e-14);
  }
  datamunge_stats_TreeRules_clear(&rules);
  stump[0].left = 0;
  CHECK_STATUS(datamunge_stats_tree_rules(tree, &rules), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree_rules: tree has a cycle");
  CHECK(!rules.rows);
  stump[0].left = 3;
  CHECK_STATUS(datamunge_stats_tree_rules(tree, &rules), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree plot: malformed node");
}

int main(void) {
  const datamunge_stats_BinaryTreeNode nodes[] = {
      {.feature = 0, .threshold = 1, .left = 1, .right = 2},
      {.leaf = 1, .depth = 1, .samples = 2, .value = 4},
      {.feature = 0, .threshold = 3, .left = 3, .right = 4, .depth = 1},
      {.leaf = 1, .depth = 2, .samples = 3, .value = 6, .impurity = 4},
      {.leaf = 1, .depth = 2, .samples = 4, .value = 9}};
  const datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("y")};
  const datamunge_stats_TreePlotView tree = {nodes, 5, names, 2, NULL, 0};
  paths_and_rules(tree);
  figures(tree);
  invalid_and_classified();
  return check_finish();
}
