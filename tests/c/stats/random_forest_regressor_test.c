#include "../check.h"

#include <datamunge/stats/random_forest_regressor.h>

typedef datamunge_stats_RandomForestRegressor Forest;
typedef datamunge_stats_RandomForestRegressorOptions Options;

static void test_bootstrap(void) {
  const double x[] = {3, 2, 1, 0}, y[] = {9, 4, 1, 0};
  const datamunge_cmat_f64 input = {x + 3, 4, 1, -1, 1};
  const datamunge_cvec_f64 response = {y + 3, 4, -1};
  Options opts = datamunge_stats_RandomForestRegressorOptions_default();
  CHECK(opts.n_trees == 100 && opts.max_depth == 10 && opts.min_samples_split == 2 && opts.min_samples_leaf == 1);
  CHECK(opts.bootstrap && opts.sample_fraction == 1 && opts.max_features == 0 && opts.seed == 42);
  opts.n_trees = 2;
  opts.sample_fraction = 0.5;
  Forest* fit = NULL;
  CHECK_OK(datamunge_stats_RandomForestRegressor_create(input, response, &opts, NULL, &fit));
  if (!fit) return;
  const datamunge_stats_RandomForestRegressorView view = datamunge_stats_RandomForestRegressor_view(fit);
  CHECK(view.tree_count == 2 && view.predictors == 1 && view.max_features == 1);
  CHECK(view.fitted.size == 4 && view.oob_rmse_path.size == 2);
  CHECK(view.fitted.data[0] == 0.5 && view.fitted.data[1] == 0.5);
  CHECK(view.fitted.data[2] == 2.5 && view.fitted.data[3] == 6.5);
  CHECK_NEAR(view.oob_rmse_path.data[0], sqrt(5.0), 1e-15);
  CHECK(view.oob_rmse_path.data[1] == 3 && view.oob_rmse == 3);
  CHECK_NEAR(view.oob_r_squared, 1.0 - 36.0 / 49.0, 1e-15);
  const datamunge_stats_RandomForestRegressorDiagnostics d = datamunge_stats_RandomForestRegressor_diagnostics(fit);
  CHECK(d.rmse == 1.5);
  CHECK_NEAR(d.r_squared, 1.0 - 9.0 / 49.0, 1e-15);
  const datamunge_stats_DecisionTreeRegressor* first = datamunge_stats_RandomForestRegressor_tree(fit, 0);
  const datamunge_stats_DecisionTreeRegressorView tree = datamunge_stats_DecisionTreeRegressor_view(first);
  CHECK(tree.node_count == 3 && tree.nodes[0].threshold == 2);
  const datamunge_cvec_f64 tree_y = datamunge_stats_DecisionTreeRegressor_responses(first);
  CHECK(tree_y.size == 2 && tree_y.data[0] == 1 && tree_y.data[1] == 9);
  CHECK(datamunge_stats_RandomForestRegressor_tree(fit, 2) == NULL);

  double means[7] = {0}, trees[12] = {0};
  CHECK_OK(datamunge_stats_RandomForestRegressor_predict(fit, input, NULL,
      (datamunge_vec_f64){means + 6, 4, -2}, (datamunge_mat_f64){trees + 1, 4, 2, 3, -1}));
  CHECK(means[6] == .5 && means[4] == .5 && means[2] == 2.5 && means[0] == 6.5 && means[1] == 0);
  CHECK(trees[1] == 1 && trees[0] == 0 && trees[4] == 1 && trees[3] == 0);
  CHECK(trees[7] == 1 && trees[6] == 4 && trees[10] == 9 && trees[9] == 4);

  const double q[] = {0, 0.5, 1};
  double quantiles[3];
  const datamunge_cmat_f64 query = datamunge_cmat_f64_of(x + 1, 1, 1);
  CHECK_OK(datamunge_stats_RandomForestRegressor_predict_quantiles(fit, query, NULL,
      (datamunge_cvec_f64){q + 2, 3, -1}, (datamunge_cvec_sz){0}, datamunge_mat_f64_of(quantiles, 1, 3)));
  CHECK(quantiles[0] == 9.0 && quantiles[1] == 4.0 && quantiles[2] == 0.0);
  const size_t duplicate[] = {0, 1, 1, 3};
  CHECK_STATUS(datamunge_stats_RandomForestRegressor_predict_quantiles(fit, query, NULL,
      datamunge_cvec_f64_of(q, 3), datamunge_cvec_sz_of(duplicate, 4), datamunge_mat_f64_of(quantiles, 1, 3)),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RandomForestRegressor: response order must be a permutation");
  const double invalid = NAN;
  CHECK_STATUS(datamunge_stats_RandomForestRegressor_predict_quantiles(fit, query, NULL,
      datamunge_cvec_f64_of(&invalid, 1), (datamunge_cvec_sz){0}, datamunge_mat_f64_of(quantiles, 1, 1)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RandomForestRegressor::predict_quantiles: probabilities must lie in [0, 1]");
  CHECK(quantiles[0] == 9.0);
  double importance = -1;
  CHECK_OK(datamunge_stats_RandomForestRegressor_feature_importance(fit, datamunge_vec_f64_of(&importance, 1)));
  CHECK(importance == 1.0);
  datamunge_stats_RandomForestRegressor_free(fit);
}

typedef struct AdapterFixture {
  double x[4];
  double y[4];
  size_t rows[4];
  int omit;
} AdapterFixture;

static datamunge_status fit_design(void* user, size_t tree, datamunge_cvec_sz sample,
    datamunge_cmat_f64* x, datamunge_cvec_f64* y, datamunge_vec_sz map) {
  AdapterFixture* f = user;
  (void)tree;
  for (size_t j = 0; j < sample.size; ++j) {
    const size_t i = datamunge_cvec_sz_get(sample, j);
    f->x[j] = -(double)i;
    f->y[j] = i < 2 ? 1 : 4;
  }
  *datamunge_vec_sz_at(map, 1) = 0;
  *x = datamunge_cmat_f64_of(f->x, sample.size, 1);
  *y = datamunge_cvec_f64_of(f->y, sample.size);
  return DATAMUNGE_OK;
}

static datamunge_status query_design(void* user, size_t tree, datamunge_cmat_f64* x, datamunge_cvec_sz* rows) {
  AdapterFixture* f = user;
  (void)tree;
  size_t n = 0;
  for (size_t i = 0; i < 4; ++i) {
    if (f->omit && i == 1) continue;
    f->rows[n] = i;
    f->x[n++] = -(double)i;
  }
  *x = datamunge_cmat_f64_of(f->x, n, 1);
  *rows = datamunge_cvec_sz_of(f->rows, n);
  return DATAMUNGE_OK;
}

static void test_callback_and_validation(void) {
  const double y[] = {1, 1, 4, 4};
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 4);
  const datamunge_cmat_f64 dimensions = datamunge_cmat_f64_of(NULL, 4, 2);
  AdapterFixture fixture = {0};
  const datamunge_stats_RandomForestQueryAdapter query = {query_design, &fixture};
  const datamunge_stats_RandomForestFitAdapter adapter = {fit_design, query, &fixture};
  Options opts = datamunge_stats_RandomForestRegressorOptions_default();
  opts.n_trees = 0;
  Forest* fit = NULL;
  CHECK_STATUS(datamunge_stats_RandomForestRegressor_create(dimensions, response, &opts, &adapter, &fit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RandomForestRegressor: n_trees must be at least 1");
  CHECK(fit == NULL);
  opts.n_trees = 3;
  opts.sample_fraction = 0;
  CHECK_STATUS(datamunge_stats_RandomForestRegressorOptions_check(&opts), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RandomForestRegressor: sample_fraction must be positive");
  opts.sample_fraction = 2;
  opts.bootstrap = false;
  CHECK_OK(datamunge_stats_RandomForestRegressor_create(dimensions, response, &opts, &adapter, &fit));
  if (!fit) return;
  const datamunge_stats_RandomForestRegressorView view = datamunge_stats_RandomForestRegressor_view(fit);
  CHECK(view.fitted.data[0] == 1 && view.fitted.data[3] == 4);
  CHECK(isnan(view.oob_rmse) && isnan(view.oob_r_squared) && isnan(view.oob_rmse_path.data[2]));
  double importance[] = {-1, -1};
  CHECK_OK(datamunge_stats_RandomForestRegressor_feature_importance(fit, datamunge_vec_f64_of(importance, 2)));
  CHECK(importance[0] == 0 && importance[1] == 1);
  fixture.omit = 1;
  double predicted[4];
  CHECK_STATUS(datamunge_stats_RandomForestRegressor_predict(fit, dimensions, NULL,
      datamunge_vec_f64_of(predicted, 4), (datamunge_mat_f64){0}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_RandomForestRegressor_predict(fit, dimensions, &query,
      datamunge_vec_f64_of(predicted, 4), (datamunge_mat_f64){0}));
  CHECK(predicted[0] == 1 && isnan(predicted[1]) && predicted[2] == 4 && predicted[3] == 4);
  const double median = .5;
  CHECK_OK(datamunge_stats_RandomForestRegressor_predict_quantiles(fit, dimensions, &query,
      datamunge_cvec_f64_of(&median, 1), (datamunge_cvec_sz){0}, datamunge_mat_f64_of(predicted, 4, 1)));
  CHECK(predicted[0] == 1 && isnan(predicted[1]) && predicted[2] == 4 && predicted[3] == 4);
  datamunge_stats_RandomForestRegressor_free(fit);
}

static void test_nan_responses(void) {
  const double y[] = {1, NAN, 4, 6};
  const datamunge_cmat_f64 input = datamunge_cmat_f64_of(NULL, 4, 0);
  Options opts = datamunge_stats_RandomForestRegressorOptions_default();
  opts.n_trees = 1;
  opts.bootstrap = false;
  Forest* fit = NULL;
  CHECK_OK(datamunge_stats_RandomForestRegressor_create(input, datamunge_cvec_f64_of(y, 4), &opts, NULL, &fit));
  if (!fit) return;
  const double p[] = {0, 0.75, 1};
  double out[3];
  CHECK_OK(datamunge_stats_RandomForestRegressor_predict_quantiles(fit, datamunge_cmat_f64_of(NULL, 1, 0),
      NULL, datamunge_cvec_f64_of(p, 3), (datamunge_cvec_sz){0}, datamunge_mat_f64_of(out, 1, 3)));
  CHECK(out[0] == 1.0 && out[1] == 6.0 && isnan(out[2]));
  datamunge_stats_RandomForestRegressor_free(fit);
}

int main(void) {
  test_bootstrap();
  test_callback_and_validation();
  test_nan_responses();
  return check_finish();
}
