#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/decision_tree_classifier.h>

typedef datamunge_stats_DecisionTreeClassifier Model;
typedef datamunge_stats_DecisionTreeClassifierOptions Options;

static void test_stump(datamunge_stats_SplitCriterion criterion) {
  const double x[] = {3, 1, 2, 1, 1, 1, 0, 1};
  const size_t y[] = {1, 1, 0, 0};
  const datamunge_cmat_f64 input = {x + 6, 4, 2, -2, 1};
  const datamunge_cvec_sz labels = {y + 3, 4, -1};
  Options opts = datamunge_stats_DecisionTreeClassifierOptions_default();
  CHECK(opts.max_depth == 5 && opts.min_samples_split == 2 && opts.min_samples_leaf == 1);
  CHECK(opts.max_features == 0 && opts.random_seed == 0 && opts.criterion == DATAMUNGE_STATS_SPLIT_GINI);
  opts.criterion = criterion;
  opts.max_depth = 1;
  Model* model = NULL;
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_create(input, labels, 2, &opts, &model));
  if (!model) return;
  const datamunge_stats_DecisionTreeClassifierView view = datamunge_stats_DecisionTreeClassifier_view(model);
  CHECK(view.node_count == 3 && view.depth == 1 && view.leaf_count == 2);
  CHECK(view.predictors == 2 && view.classes == 2 && view.accuracy == 1);
  CHECK(view.nodes[0].threshold == 1.5 && view.nodes[0].feature == 0 && view.nodes[0].value == 0.0);
  CHECK(view.nodes[0].class_counts[0] == 2 && view.nodes[0].class_counts[1] == 2);
  CHECK(view.nodes[0].impurity == (criterion == DATAMUNGE_STATS_SPLIT_GINI ? 0.5 : 1.0));
  CHECK(view.nodes[0].left == 1 && view.nodes[0].right == 2);
  CHECK(view.nodes[1].value == 0.0 && view.nodes[2].value == 1.0);
  CHECK(view.fitted.data[0] == 0 && view.fitted.data[3] == 1);
  const double query[] = {0.0, 4.0, 1.5, -1.0, NAN, 0.0};
  double p[9] = {0};
  size_t predicted[5] = {9, 9, 9, 9, 9};
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_predict(model, datamunge_cmat_f64_of(query, 3, 2),
      (datamunge_vec_sz){predicted + 4, 3, -2}, (datamunge_mat_f64){p + 1, 3, 2, 3, -1}));
  CHECK(predicted[4] == 0 && predicted[2] == 0 && predicted[0] == 1 && predicted[1] == 9 && predicted[3] == 9);
  CHECK(p[1] == 1 && p[0] == 0 && p[4] == 1 && p[3] == 0 && p[7] == 0 && p[6] == 1);
  CHECK_STATUS(datamunge_stats_DecisionTreeClassifier_predict_row(model, datamunge_cvec_f64_of(query, 1), predicted),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DecisionTreeClassifier::predict_row: expected 2 predictor values, got 1");
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_predict_row(model, datamunge_cvec_f64_of(query, 2), predicted));
  CHECK(predicted[0] == 0);
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_confusion_matrix(model, datamunge_mat_f64_of(p, 2, 2)));
  CHECK(p[0] == 2 && p[1] == 0 && p[2] == 0 && p[3] == 2);
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_feature_importance(model, datamunge_vec_f64_of(p, 2)));
  CHECK(p[0] == 1.0 && p[1] == 0.0);

  const datamunge_text features[] = {datamunge_text_of("height"), datamunge_text_of("width")};
  const datamunge_text classes[] = {datamunge_text_of("a < b"), datamunge_text_of("c > d")};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(datamunge_stats_DecisionTreeClassifier_plot_tree(model, features, classes, 2, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(diagram == NULL);
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_plot_tree(model, features, classes, 3, &diagram));
  if (diagram) {
    char* svg = NULL;
    size_t size = 0;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &size));
    CHECK_CONTAINS(svg, "a &lt; b");
    CHECK_CONTAINS(svg, "≤ 1.5");
    CHECK(size > 0);
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
  }
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_DecisionTreeClassifier_plot_decision_regions(model, 0, 1, features, classes, 4, &builder));
    datamunge_plot_PlotView region = {0};
    datamunge_plot_RPlot_view(plot, &region);
    CHECK(region.n_series == 2);
    if (region.n_series == 2)
      CHECK(region.series[0].nx == 8 && region.series[1].nx == 8);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_DecisionTreeClassifier_free(model);
}

static void test_controls(void) {
  const double x[] = {0, 1, 2, 3};
  const size_t y[] = {0, 0, 1, 1};
  const datamunge_cmat_f64 input = datamunge_cmat_f64_of(x, 4, 1);
  const datamunge_cvec_sz labels = datamunge_cvec_sz_of(y, 4);
  Model* model = NULL;
  CHECK_STATUS(datamunge_stats_DecisionTreeClassifier_create(input, labels, 1, NULL, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DecisionTreeClassifier: response must have at least 2 distinct classes, found 1");
  Options options = datamunge_stats_DecisionTreeClassifierOptions_default();
  options.max_depth = 0;
  CHECK_STATUS(datamunge_stats_DecisionTreeClassifier_create(input, labels, 2, &options, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DecisionTreeClassifier: max_depth must be at least 1");
  CHECK(model == NULL);
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_create(datamunge_cmat_f64_of(NULL, 4, 0), labels, 2, NULL, &model));
  const datamunge_stats_DecisionTreeClassifierView view = datamunge_stats_DecisionTreeClassifier_view(model);
  CHECK(view.node_count == 1 && view.leaf_count == 1 && view.depth == 0 && view.accuracy == .5);
  if (model) {
    CHECK(view.nodes[0].value == 0);
    double p[2];
    CHECK_OK(datamunge_stats_DecisionTreeClassifier_predict(model, datamunge_cmat_f64_of(NULL, 1, 0),
        (datamunge_vec_sz){0}, datamunge_mat_f64_of(p, 1, 2)));
    CHECK(p[0] == 0.5 && p[1] == 0.5);
    datamunge_stats_DecisionTreeClassifier_free(model);
  }
}

static void test_nan_predictor(void) {
  const double x[] = {0, NAN, 1, 2, 3};
  const size_t y[] = {0, 1, 0, 1, 1};
  Model* model = NULL;
  CHECK_OK(datamunge_stats_DecisionTreeClassifier_create(datamunge_cmat_f64_of(x, 5, 1),
      datamunge_cvec_sz_of(y, 5), 2, NULL, &model));
  if (!model) return;
  const datamunge_stats_DecisionTreeClassifierView fit = datamunge_stats_DecisionTreeClassifier_view(model);
  CHECK(fit.node_count == 3 && fit.nodes[0].threshold == 1.5);
  CHECK(fit.accuracy == 1.0 && fit.fitted.data[1] == 1);
  datamunge_stats_DecisionTreeClassifier_free(model);
}

int main(void) {
  test_stump(DATAMUNGE_STATS_SPLIT_GINI);
  test_stump(DATAMUNGE_STATS_SPLIT_ENTROPY);
  test_controls();
  test_nan_predictor();
  return check_finish();
}
