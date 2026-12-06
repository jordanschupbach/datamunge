#include "../check.h"

#include <datamunge/stats/gbm_regressor.h>

typedef datamunge_stats_GBMRegressor Model;
typedef datamunge_stats_GBMRegressorOptions Options;

static void check_fit(void) {
  const double packed[] = {3, -9, 2, -9, 1, -9, 0};
  const double response[] = {4, -9, 4, -9, 0, -9, 0};
  const datamunge_cmat_f64 x = {packed + 6, 4, 1, -2, 1};
  const datamunge_cvec_f64 y = {response + 6, 4, -2};
  Options opt = datamunge_stats_GBMRegressorOptions_default();
  CHECK(opt.n_trees == 100 && opt.learning_rate == 0.1 && opt.max_depth == 3);
  CHECK(opt.min_samples_split == 2 && opt.min_samples_leaf == 1 && opt.subsample == 1 && opt.seed == 42);
  opt.n_trees = 2;
  opt.learning_rate = 0.5;
  Model* fit = NULL;
  CHECK_OK(datamunge_stats_GBMRegressor_create(x, y, &opt, &fit));
  if (!fit) return;
  const datamunge_stats_GBMRegressorView view = datamunge_stats_GBMRegressor_view(fit);
  CHECK(view.initial_prediction == 2.0 && view.predictors == 1);
  CHECK(view.fitted.size == 4 && view.training_deviance.size == 2);
  CHECK(view.fitted.data[0] == 0.5 && view.fitted.data[1] == 0.5);
  CHECK(view.fitted.data[2] == 3.5 && view.fitted.data[3] == 3.5);
  CHECK(view.training_deviance.data[0] == 1.0 && view.training_deviance.data[1] == 0.25);
  const datamunge_stats_GBMRegressorDiagnostics d = datamunge_stats_GBMRegressor_diagnostics(fit);
  CHECK(d.r_squared == 0.9375 && d.rmse == 0.5);

  const datamunge_stats_DecisionTreeRegressor* tree = datamunge_stats_GBMRegressor_tree(fit, 0);
  CHECK(tree != NULL);
  const datamunge_stats_DecisionTreeRegressorView t = datamunge_stats_DecisionTreeRegressor_view(tree);
  CHECK(t.node_count == 3 && t.nodes[0].threshold == 1.5);
  CHECK(t.fitted.data[0] == -2.0 && t.fitted.data[3] == 2.0);
  const datamunge_cvec_f64 tree_y = datamunge_stats_DecisionTreeRegressor_responses(tree);
  CHECK(tree_y.size == 4 && tree_y.data[0] == -2.0 && tree_y.data[3] == 2.0);
  CHECK(datamunge_stats_GBMRegressor_tree(fit, 2) == NULL);

  const double raw_query[] = {0, 3};
  const datamunge_cmat_f64 query = datamunge_cmat_f64_of(raw_query, 2, 1);
  const size_t rounds[] = {0, 2, 1, 2};
  double scores[12] = {0};
  const datamunge_mat_f64 out = {scores + 1, 4, 2, 3, -1};
  CHECK_OK(datamunge_stats_GBMRegressor_staged_predict(fit, query, (datamunge_cvec_sz){rounds + 3, 4, -1}, out));
  const double expected[] = {3.5, 0.5, 0, 3.0, 1.0, 0, 3.5, 0.5, 0, 2, 2, 0};
  for (size_t i = 0; i < 12; ++i) CHECK(scores[i] == expected[i]);
  CHECK_OK(datamunge_stats_GBMRegressor_predict(fit, query, (datamunge_vec_f64){scores + 4, 2, -3}));
  CHECK(scores[4] == 0.5 && scores[1] == 3.5);
  const size_t invalid = 3;
  CHECK_STATUS(datamunge_stats_GBMRegressor_staged_predict(fit, query, datamunge_cvec_sz_of(&invalid, 1),
      datamunge_mat_f64_of(scores, 1, 2)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GBMRegressor::staged_predict: round count above n_trees()");
  CHECK(scores[0] == 3.5);
  CHECK_OK(datamunge_stats_GBMRegressor_staged_predict(fit, query, (datamunge_cvec_sz){0},
      datamunge_mat_f64_of(NULL, 0, 2)));
  CHECK_OK(datamunge_stats_GBMRegressor_predict(fit, datamunge_cmat_f64_of(NULL, 0, 1),
      datamunge_vec_f64_of(NULL, 0)));
  double importance = -1;
  CHECK_OK(datamunge_stats_GBMRegressor_feature_importance(fit, datamunge_vec_f64_of(&importance, 1)));
  CHECK(importance == 1.0);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_STATUS(datamunge_stats_GBMRegressor_plot_training_deviance(fit, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_GBMRegressor_plot_training_deviance(fit, &builder));
    datamunge_plot_PlotView plot_view = {0};
    datamunge_plot_RPlot_view(plot, &plot_view);
    CHECK(plot_view.n_series == 1 && plot_view.series[0].nx == 2 && plot_view.series[0].ny == 2);
    CHECK(plot_view.series[0].x[0] == 1.0 && plot_view.series[0].x[1] == 2.0);
    CHECK(plot_view.series[0].y[0] == 1.0 && plot_view.series[0].y[1] == 0.25);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_GBMRegressor_free(fit);
}

static void check_options_and_sampling(void) {
  const double x[] = {0, 1, 2, 3}, y[] = {0, 0, 4, 4};
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(x, 4, 1);
  const datamunge_cvec_f64 target = datamunge_cvec_f64_of(y, 4);
  Options opt = datamunge_stats_GBMRegressorOptions_default();
  opt.n_trees = 0;
  Model* fit = NULL;
  CHECK_STATUS(datamunge_stats_GBMRegressor_create(design, target, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GBMRegressor: n_trees must be at least 1");
  CHECK(fit == NULL);
  opt.n_trees = 4;
  opt.subsample = 0.0;
  CHECK_STATUS(datamunge_stats_GBMRegressorOptions_check(&opt), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GBMRegressor: subsample must be in (0, 1]");
  opt.subsample = 0.5;
  opt.learning_rate = 0.5;
  opt.max_depth = 0;
  CHECK_STATUS(datamunge_stats_GBMRegressor_create(design, target, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DecisionTreeRegressor: max_depth must be at least 1");
  opt.max_depth = 1;
  CHECK_STATUS(datamunge_stats_GBMRegressor_create(datamunge_cmat_f64_of(NULL, 4, 0), target, &opt, &fit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: unknown column: x0");
  CHECK_OK(datamunge_stats_GBMRegressor_create(design, target, &opt, &fit));
  if (fit) {
    for (size_t r = 0; r < 4; ++r) {
      const datamunge_stats_DecisionTreeRegressor* tree = datamunge_stats_GBMRegressor_tree(fit, r);
      const datamunge_stats_DecisionTreeRegressorView t = datamunge_stats_DecisionTreeRegressor_view(tree);
      CHECK(t.node_count == 3 && t.nodes[0].samples == 2);
      CHECK(t.nodes[0].threshold == (r < 3 ? 1.5 : 2.0));
      const datamunge_cvec_f64 res = datamunge_stats_DecisionTreeRegressor_responses(tree);
      CHECK(res.data[0] == -2.0 / (double)(1u << r) && res.data[1] == -res.data[0]);
    }
    const datamunge_stats_GBMRegressorView view = datamunge_stats_GBMRegressor_view(fit);
    CHECK(view.fitted.data[0] == 0.125 && view.fitted.data[2] == 3.625 && view.fitted.data[3] == 3.875);
    datamunge_stats_GBMRegressor_free(fit);
  }
  opt.subsample = 0.001;
  CHECK_OK(datamunge_stats_GBMRegressor_create(design, target, &opt, &fit));
  if (fit) {
    const datamunge_stats_DecisionTreeRegressorView t =
        datamunge_stats_DecisionTreeRegressor_view(datamunge_stats_GBMRegressor_tree(fit, 0));
    CHECK(t.node_count == 1 && t.nodes[0].samples == 1);
    double importance = -1;
    CHECK_OK(datamunge_stats_GBMRegressor_feature_importance(fit, datamunge_vec_f64_of(&importance, 1)));
    CHECK(importance == 0.0);
    datamunge_stats_GBMRegressor_free(fit);
  }
  opt.subsample = NAN;
  CHECK_OK(datamunge_stats_GBMRegressor_create(design, target, &opt, &fit));
  if (fit) {
    const datamunge_stats_DecisionTreeRegressorView t =
        datamunge_stats_DecisionTreeRegressor_view(datamunge_stats_GBMRegressor_tree(fit, 0));
    CHECK(t.nodes[0].samples == 4);
    datamunge_stats_GBMRegressor_free(fit);
  }
  CHECK(datamunge_stats_GBMRegressor_view(NULL).fitted.size == 0);
  CHECK(datamunge_stats_GBMRegressor_tree(NULL, 0) == NULL);
  CHECK(isnan(datamunge_stats_GBMRegressor_diagnostics(NULL).rmse));
}

int main(void) {
  check_fit();
  check_options_and_sampling();
  return check_finish();
}
