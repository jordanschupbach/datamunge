#include <datamunge/algorithms/id3_diagnostics.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_text*                 names = NULL;
  const datamunge_algorithms_ID3Samples data  = datamunge_algorithms_id3_tennis(&names);
  CHECK(data.layout.rows == 14 && data.layout.offsets[14] == 56 && data.labels[13] == 0);
  datamunge_algorithms_ID3Split* splits = NULL;
  size_t                         count  = 0;
  CHECK_OK(datamunge_algorithms_id3_split_table(data, 4, &splits, &count));
  CHECK(count == 4 && splits[0].branches == 3 && fabs(splits[0].gain - 0.24675) < 1e-5);
  datamunge_free(splits);
  datamunge_algorithms_ID3Branch* branches = NULL;
  CHECK_OK(datamunge_algorithms_id3_branch_table(data, 0, &branches, &count));
  CHECK(count == 3 && branches[1].value == 1 && branches[1].rows == 4 && branches[1].entropy == 0);
  CHECK(branches[0].majority == 0 && branches[2].majority == 1);
  datamunge_free(branches);

  datamunge_algorithms_DecisionTree tree = {0};
  CHECK_OK(datamunge_algorithms_id3_train(
      &data.layout, data.values, data.labels, data.label_count, 0, &tree));
  size_t* depths = NULL;
  CHECK_OK(datamunge_algorithms_id3_node_depths(&tree, &depths));
  CHECK(tree.node_count >= 5 && depths[0] == 0 && depths[1] == 1);
  datamunge_free(depths);
  datamunge_algorithms_ID3TraceRow* trace     = NULL;
  const int                         unknown[] = {99, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_id3_trace(&tree, unknown, 4, &trace, &count));
  CHECK(count == 1 && trace[0].feature == 0 && trace[0].prediction == 1 && trace[0].unseen);
  datamunge_free(trace);
  trace = NULL;
  CHECK_STATUS(
      datamunge_algorithms_id3_trace(&tree, NULL, 0, &trace, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "id3_predict: short query");
  datamunge_algorithms_ID3Evaluation evaluation = {0};
  CHECK_OK(datamunge_algorithms_id3_evaluate(&tree, data, &evaluation));
  CHECK(evaluation.correct == 14 && evaluation.accuracy == 1 && evaluation.fallbacks == 0);
  CHECK(evaluation.baseline_accuracy == 9. / 14);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_algorithms_plot_id3_tree(&builder, &tree, names, 4));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series > tree.node_count && view.settings->y_min == -2.45);
  datamunge_plot_RPlot_free(plot);
  tree.child_nodes[tree.nodes[0].child_begin] = 0;
  CHECK_STATUS(datamunge_algorithms_id3_node_depths(&tree, &depths), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "id3: invalid or repeated child");
  datamunge_algorithms_DecisionTree_free(&tree);

  const char                             raw[]    = {'x', '\0', 'y'};
  const datamunge_algorithms_ID3Category values[] = {
      {false, 0, datamunge_text_n(raw, sizeof raw)},
      {true, -0., {0}},
      {true, 0., {0}},
      {false, 0, datamunge_text_of("x")},
      {false, 0, datamunge_text_n(raw, sizeof raw)}};
  int codes[5];
  CHECK_OK(datamunge_algorithms_id3_learn_levels(values, 5, codes));
  CHECK(codes[0] == 0 && codes[1] == 1 && codes[2] == 1 && codes[3] == 2 && codes[4] == 0);
  const datamunge_algorithms_ID3Level frozen[] = {{values[1], 1}, {values[3], 2}, {values[0], 0}};
  const datamunge_algorithms_ID3Category queries[] = {
      values[4], {true, 10, {0}}, values[2], values[3]};
  CHECK_OK(datamunge_algorithms_id3_encode_levels(frozen, 3, queries, 4, codes));
  CHECK(codes[0] == 0 && codes[1] == -1 && codes[2] == 1 && codes[3] == 2);
  return check_finish();
}
