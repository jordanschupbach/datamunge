#include "../check.h"

#include <datamunge/stats/random_forest_classifier.h>

typedef datamunge_stats_RandomForestClassifier Forest;
typedef datamunge_stats_RandomForestClassifierOptions Options;

static void test_bootstrap(void) {
  const double x[] = {3, 2, 1, 0};
  const size_t y[] = {1, 1, 0, 0};
  const datamunge_cmat_f64 input = {x + 3, 4, 1, -1, 1};
  const datamunge_cvec_sz truth = {y + 3, 4, -1};
  Options opts = datamunge_stats_RandomForestClassifierOptions_default();
  CHECK(opts.n_trees == 100 && opts.max_depth == 10 && opts.max_features == 0);
  CHECK(opts.bootstrap && opts.seed == 42 && opts.sample_fraction == 1.0);
  opts.n_trees = 2;
  opts.sample_fraction = 0.5;
  Forest* fit = NULL;
  CHECK_OK(datamunge_stats_RandomForestClassifier_create(input, truth, 2, &opts, NULL, NULL, &fit));
  if (!fit) return;
  const datamunge_stats_RandomForestClassifierView view = datamunge_stats_RandomForestClassifier_view(fit);
  CHECK(view.n_trees == 2 && view.max_features == 1 && view.predictors == 1 && view.classes == 2);
  CHECK(view.accuracy == 0.75 && view.oob_accuracy == 0.75);
  CHECK(view.oob_path.size == 2 && view.oob_path.data[0] == .5 && view.oob_path.data[1] == .75);
  CHECK(view.oob_tree_accuracy.data[0] == .5 && view.oob_tree_accuracy.data[1] == 1.0);
  CHECK(view.oob_class_error.rows == 2 && view.oob_class_error.cols == 2);
  CHECK(datamunge_cmat_f64_get(view.oob_class_error, 0, 0) == 0.0);
  CHECK(datamunge_cmat_f64_get(view.oob_class_error, 1, 0) == 1.0);
  CHECK(datamunge_cmat_f64_get(view.oob_class_error, 1, 1) == .5);
  CHECK(view.fitted.data[0] == 0 && view.fitted.data[1] == 0 && view.fitted.data[2] == 0 && view.fitted.data[3] == 1);
  CHECK(view.oob_class.data[0] == 0 && view.oob_class.data[2] == 0 && view.oob_class.data[3] == 1);
  for (size_t i = 0; i < 4; ++i) CHECK(view.oob_count.data[i] == 1);
  const datamunge_stats_RandomForestClassifierTree t = datamunge_stats_RandomForestClassifier_tree(fit, 0);
  CHECK(t.in_bag.data[0] == 0 && t.in_bag.data[1] == 1 && t.in_bag.data[2] == 0 && t.in_bag.data[3] == 1);
  CHECK(t.random_seed == UINT64_C(42000127));
  CHECK(datamunge_stats_DecisionTreeClassifier_view(t.tree).nodes[0].threshold == 2.0);
  CHECK(datamunge_cmat_sz_get(view.training_leaves, 0, 2) == 1 && datamunge_cmat_sz_get(view.training_leaves, 1, 2) == 2);
  CHECK(datamunge_stats_RandomForestClassifier_tree(fit, 2).tree == NULL);

  double shares[12] = {0}, per_row[4];
  size_t labels[7] = {0};
  CHECK_OK(datamunge_stats_RandomForestClassifier_predict(fit, input, (datamunge_vec_sz){labels + 6, 4, -2},
      (datamunge_mat_f64){shares + 1, 4, 2, 3, -1}));
  CHECK(labels[6] == 0 && labels[4] == 0 && labels[2] == 0 && labels[0] == 1);
  CHECK(shares[7] == .5 && shares[6] == .5 && shares[10] == 0.0 && shares[9] == 1.0);
  CHECK_OK(datamunge_stats_RandomForestClassifier_tree_votes(fit, datamunge_cvec_f64_of(x + 1, 1),
      datamunge_vec_sz_of(labels, 2), datamunge_vec_f64_of(shares, 2)));
  CHECK(labels[0] == 0 && labels[1] == 1 && shares[0] == .5 && shares[1] == .5);
  CHECK_STATUS(datamunge_stats_RandomForestClassifier_tree_votes(fit, datamunge_cvec_f64_of(x, 2),
      datamunge_vec_sz_of(labels, 2), (datamunge_vec_f64){0}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RandomForestClassifier::tree_votes: expected 1 predictor values, got 2");
  CHECK_OK(datamunge_stats_RandomForestClassifier_oob(fit, datamunge_mat_f64_of(shares, 4, 2),
      datamunge_vec_f64_of(per_row, 4)));
  CHECK(shares[4] == 1 && shares[5] == 0 && shares[6] == 0 && shares[7] == 1);
  CHECK(per_row[0] == 1 && per_row[1] == 1 && per_row[2] == -1 && per_row[3] == 1);
  datamunge_stats_RandomForestStrength strength = {0};
  CHECK_OK(datamunge_stats_RandomForestClassifier_strength_correlation(fit, &strength));
  CHECK(strength.rows == 4 && strength.strength == .5 && strength.mean_tree_sd == .5);
  CHECK(strength.margin_variance == .75 && strength.correlation == 3 && strength.error_bound == 9);
  CHECK_OK(datamunge_stats_RandomForestClassifier_confusion_matrix(fit, datamunge_mat_f64_of(shares, 2, 2)));
  CHECK(shares[0] == 2 && shares[1] == 0 && shares[2] == 1 && shares[3] == 1);
  CHECK_OK(datamunge_stats_RandomForestClassifier_feature_importance(fit, datamunge_vec_f64_of(shares, 1)));
  CHECK(shares[0] == 1);
  CHECK_OK(datamunge_stats_RandomForestClassifier_permutation_importance(fit, 42,
      datamunge_vec_f64_of(shares, 1), datamunge_vec_f64_of(shares + 1, 1)));
  CHECK(isfinite(shares[0]) && isfinite(shares[1]));
  datamunge_stats_RandomForestClassifier_free(fit);
}

typedef struct Adapted {
  size_t attempts;
  double x[4];
  size_t y[4];
} Adapted;

static datamunge_status bag_callback(void* user, size_t t, datamunge_cvec_sz sample,
    datamunge_stats_RandomForestClassifierBag* out) {
  Adapted* a = user;
  if (a->attempts++ == 0) return DATAMUNGE_INVALID_ARGUMENT;
  if (t || sample.size != 4) return DATAMUNGE_RUNTIME_ERROR;
  static const size_t map[] = {0, 1}, cols[] = {1}, reverse[] = {SIZE_MAX, 0};
  for (size_t i = 0; i < 4; ++i) {
    const size_t r = sample.data[i];
    a->x[i] = (double)r;
    a->y[i] = r / 2;
  }
  *out = (datamunge_stats_RandomForestClassifierBag){datamunge_cmat_f64_of(a->x, 4, 1),
      datamunge_cvec_sz_of(a->y, 4), datamunge_cvec_sz_of(map, 2), datamunge_cvec_sz_of(cols, 1),
      datamunge_cvec_sz_of(reverse, 2), NULL};
  return DATAMUNGE_OK;
}

static void test_adapter(void) {
  const double x[] = {0, 0, 0, 1, 0, 2, 0, 3};
  const size_t y[] = {0, 0, 1, 1};
  const datamunge_cmat_f64 input = datamunge_cmat_f64_of(x, 4, 2);
  const datamunge_cvec_sz target = datamunge_cvec_sz_of(y, 4);
  Options opts = datamunge_stats_RandomForestClassifierOptions_default();
  opts.n_trees = 1;
  opts.bootstrap = false;
  opts.sample_fraction = 0.25;
  Forest* fit = NULL;
  CHECK_STATUS(datamunge_stats_RandomForestClassifier_create(input, target, 2, &opts, NULL, NULL, &fit),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "could not draw a bootstrap sample");
  CHECK(fit == NULL);

  opts.sample_fraction = 1.0;
  Adapted adapter = {0};
  CHECK_OK(datamunge_stats_RandomForestClassifier_create(input, target, 2, &opts, bag_callback, &adapter, &fit));
  if (!fit) return;
  CHECK(adapter.attempts == 2);
  CHECK(datamunge_stats_RandomForestClassifier_tree(fit, 0).random_seed == UINT64_C(42000128));
  const datamunge_stats_RandomForestClassifierView view = datamunge_stats_RandomForestClassifier_view(fit);
  CHECK(view.accuracy == 1 && isnan(view.oob_accuracy) && isnan(view.oob_path.data[0]));
  CHECK(isnan(view.oob_tree_accuracy.data[0]) && view.oob_class.data[0] == SIZE_MAX);
  double importance[2];
  CHECK_OK(datamunge_stats_RandomForestClassifier_feature_importance(fit, datamunge_vec_f64_of(importance, 2)));
  CHECK(importance[0] == 0.0 && importance[1] == 1.0);
  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b")};
  const datamunge_text classes[] = {datamunge_text_of("one"), datamunge_text_of("two")};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_RandomForestClassifier_plot_decision_regions(fit, 0, 1, names, classes, 4, NULL, &builder));
    datamunge_plot_PlotView plotted = {0};
    datamunge_plot_RPlot_view(plot, &plotted);
    CHECK(plotted.n_series >= 2);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_RandomForestClassifier_free(fit);
}

int main(void) {
  test_bootstrap();
  test_adapter();
  return check_finish();
}
