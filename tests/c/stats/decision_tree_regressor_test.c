#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/decision_tree_regressor.h>

typedef datamunge_stats_DecisionTreeRegressor Tree;
typedef datamunge_stats_DecisionTreeRegressorOptions Options;

static void check_stump(void) {
  const double design[] = {-9, 3, -9, 2, -9, 1, -9, 0};
  const double y[] = {4, 0, 4, 0, 1, 0, 1};
  const datamunge_cmat_f64 x = {design + 7, 4, 1, -2, 1};
  const datamunge_cvec_f64 response = {y + 6, 4, -2};
  Options opts = datamunge_stats_DecisionTreeRegressorOptions_default();
  CHECK(opts.max_depth == 5 && opts.min_samples_split == 2 && opts.min_samples_leaf == 1);
  CHECK(opts.max_features == 0 && opts.random_seed == 0 && opts.min_impurity_decrease == 0);
  opts.max_depth = 1;
  Tree* model = NULL;
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_create(x, response, &opts, &model));
  if (!model) return;
  const datamunge_stats_DecisionTreeRegressorView fit = datamunge_stats_DecisionTreeRegressor_view(model);
  CHECK(fit.node_count == 3 && fit.leaf_count == 2 && fit.depth == 1);
  CHECK(fit.predictors == 1 && fit.fitted.size == 4 && fit.node_sse.size == 3);
  CHECK(fit.nodes[0].feature == 0 && fit.nodes[0].threshold == 1.5);
  CHECK(fit.nodes[0].leaf == 0 && fit.nodes[0].left == 1 && fit.nodes[0].right == 2);
  CHECK(fit.nodes[0].class_counts == NULL && fit.nodes[0].class_count == 0);
  CHECK(fit.nodes[0].samples == 4 && fit.nodes[0].value == 2.5 && fit.nodes[0].impurity == 2.25);
  CHECK(fit.node_sse.data[0] == 9.0 && fit.node_sse.data[1] == 0.0 && fit.node_sse.data[2] == 0.0);
  CHECK(fit.nodes[1].leaf == 1 && fit.nodes[1].value == 1.0);
  CHECK(fit.nodes[2].leaf == 1 && fit.nodes[2].value == 4.0);
  CHECK(fit.fitted.data[0] == 1.0 && fit.fitted.data[3] == 4.0);

  const double query[] = {1.5, 2.0, NAN};
  double predicted[] = {0, -1, 0, -1, 0};
  size_t leaf[] = {0, 99, 0, 99, 0};
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_predict(model, datamunge_cmat_f64_of(query, 3, 1),
      (datamunge_vec_f64){predicted + 4, 3, -2}, (datamunge_vec_sz){leaf, 3, 2}));
  CHECK(predicted[0] == 4.0 && predicted[2] == 4.0 && predicted[4] == 1.0);
  CHECK(predicted[1] == -1.0 && predicted[3] == -1.0);
  CHECK(leaf[0] == 1 && leaf[2] == 2 && leaf[4] == 2 && leaf[1] == 99 && leaf[3] == 99);
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_predict(model, x, datamunge_vec_f64_of(predicted, 3),
      (datamunge_vec_sz){0}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(predicted[0] == 4.0);
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_predict(model, datamunge_cmat_f64_of(NULL, 0, 1),
      (datamunge_vec_f64){0}, (datamunge_vec_sz){0}));
  double importance;
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_feature_importance(model, datamunge_vec_f64_of(&importance, 1)));
  CHECK(importance == 1.0);
  const datamunge_stats_DecisionTreeRegressorDiagnostics metrics = datamunge_stats_DecisionTreeRegressor_diagnostics(model);
  CHECK(metrics.r_squared == 1.0 && metrics.rmse == 0.0);

  const datamunge_text name[] = {datamunge_text_of("height < limit")};
  datamunge_plot_Diagram* d = NULL;
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_plot_tree(model, name, 1, 2, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DecisionTreeRegressor::plot_tree: node cap exceeded");
  CHECK(d == NULL);
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_plot_tree(model, name, 1, 3, &d));
  datamunge_stats_DecisionTreeRegressor_free(model);
  char* svg = NULL;
  size_t length = 0;
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &length));
  CHECK_CONTAINS(svg, "<svg");
  CHECK_CONTAINS(svg, "height &lt; limit");
  CHECK_CONTAINS(svg, "predict 1");
  CHECK_CONTAINS(svg, "predict 4");
  CHECK(length > 0);
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);
}

static void check_controls(void) {
  const double data[] = {0, 0, 1, 1, 2, 2, 3, 3};
  const double y[] = {1, 1, 4, 4};
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 4);
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(data, 4, 2);
  Tree* model = NULL;
  Options opts = datamunge_stats_DecisionTreeRegressorOptions_default();
  opts.max_depth = 0;
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_create(x, response, &opts, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DecisionTreeRegressor: max_depth must be at least 1");
  CHECK(model == NULL);
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_create(x, datamunge_cvec_f64_of(y, 3), NULL, &model),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_create(x, response, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_create(
      (datamunge_cmat_f64){data, SIZE_MAX, 1, 0, 0}, (datamunge_cvec_f64){y, SIZE_MAX, 0}, NULL, &model),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_stats_DecisionTreeRegressor_create(datamunge_cmat_f64_of(NULL, 4, 0), response, NULL, &model));
  if (model) {
    const datamunge_stats_DecisionTreeRegressorView fit = datamunge_stats_DecisionTreeRegressor_view(model);
    CHECK(fit.node_count == 1 && fit.depth == 0 && fit.nodes[0].value == 2.5);
    const datamunge_stats_DecisionTreeRegressorDiagnostics d = datamunge_stats_DecisionTreeRegressor_diagnostics(model);
    CHECK(d.r_squared == 0.0 && d.rmse == 1.5);
    datamunge_stats_DecisionTreeRegressor_free(model);
  }
  for (size_t mode = 0; mode < 5; ++mode) {
    opts = datamunge_stats_DecisionTreeRegressorOptions_default();
    if (mode == 1) opts.min_impurity_decrease = 9;
    if (mode == 2) opts.min_samples_leaf = 3;
    if (mode == 3) opts.min_samples_split = 5;
    if (mode == 4) opts.max_features = 1; /* Seed zero draws feature 1 first. */
    CHECK_OK(datamunge_stats_DecisionTreeRegressor_create(x, response, &opts, &model));
    if (!model) continue;
    const datamunge_stats_DecisionTreeRegressorView fit = datamunge_stats_DecisionTreeRegressor_view(model);
    if (mode == 0 || mode == 4) {
      CHECK(fit.node_count == 3 && fit.nodes[0].feature == (mode == 4 ? 1u : 0u));
    } else {
      CHECK(fit.node_count == 1);
      double importance[] = {-1, -1};
      CHECK_OK(datamunge_stats_DecisionTreeRegressor_feature_importance(model, datamunge_vec_f64_of(importance, 2)));
      CHECK(importance[0] == 0.0 && importance[1] == 0.0);
    }
    datamunge_stats_DecisionTreeRegressor_free(model);
  }
  CHECK(datamunge_stats_DecisionTreeRegressor_view(NULL).node_count == 0);
  CHECK(isnan(datamunge_stats_DecisionTreeRegressor_diagnostics(NULL).rmse));
  datamunge_plot_Diagram* d = NULL;
  CHECK_STATUS(datamunge_stats_DecisionTreeRegressor_plot_tree(NULL, NULL, 0, 0, &d), DATAMUNGE_LOGIC_ERROR);
  CHECK(d == NULL);
}

int main(void) {
  check_stump();
  check_controls();
  return check_finish();
}
