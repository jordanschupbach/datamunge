/* C tests for datamunge/stats/tree_pruning.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/tree_pruning.h>

#include <math.h>
#include <string.h>

#include "../check.h"

/* y = {0, 0, 4, 4} split at x <= 0: root mean 2 (MSE 4, risk 16), two pure leaves. */
static void make_tree(datamunge_stats_BinaryTreeNode* t) {
  memset(t, 0, 3 * sizeof *t);
  t[0].leaf = 0, t[0].feature = 0, t[0].threshold = 0, t[0].left = 1, t[0].right = 2;
  t[0].samples = 4, t[0].value = 2, t[0].impurity = 4;
  t[1].leaf = 1, t[1].depth = 1, t[1].samples = 2, t[1].value = 0;
  t[2].leaf = 1, t[2].depth = 1, t[2].samples = 2, t[2].value = 4;
}

static datamunge_status fit_same(void* user, const size_t* train, size_t n_train,
                                 const datamunge_stats_BinaryTreeNode** nodes, size_t* n_nodes) {
  (void)train;
  (void)n_train;
  *nodes = (const datamunge_stats_BinaryTreeNode*)user;
  *n_nodes = 3;
  return DATAMUNGE_OK;
}

static datamunge_status fit_fail(void* user, const size_t* train, size_t n_train,
                                 const datamunge_stats_BinaryTreeNode** nodes, size_t* n_nodes) {
  (void)user, (void)train, (void)n_train, (void)nodes, (void)n_nodes;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit failed");
}

static void test_path(void) {
  datamunge_stats_BinaryTreeNode t[3];
  datamunge_stats_PruningPath path;
  datamunge_stats_BinaryTreeNode* pruned = NULL;
  size_t np = 0;
  double v = 0;
  const double xl = -1, xr = 1;
  make_tree(t);
  CHECK_OK(datamunge_stats_cost_complexity_path(t, 3, &path));
  CHECK(path.n_steps == 2);
  CHECK(path.steps[0].alpha == 0 && path.steps[0].leaves == 2 && path.steps[0].risk == 0 && path.steps[0].n_nodes == 3);
  CHECK(path.steps[1].alpha == 16 && path.steps[1].leaves == 1 && path.steps[1].risk == 16);
  CHECK(path.steps[1].n_nodes == 1 && path.steps[1].tree[0].leaf && path.steps[1].tree[0].left == 0);
  datamunge_stats_PruningPath_clear(&path);
  CHECK(path.steps == NULL && path.n_steps == 0);
  CHECK_OK(datamunge_stats_prune_tree(t, 3, 10, &pruned, &np));
  CHECK(np == 3);
  datamunge_free(pruned);
  CHECK_OK(datamunge_stats_prune_tree(t, 3, 16, &pruned, &np));
  CHECK(np == 1 && pruned[0].value == 2);
  datamunge_free(pruned);
  CHECK_STATUS(datamunge_stats_prune_tree(t, 3, -1, &pruned, &np), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prune_tree: alpha must be non-negative");
  CHECK_OK(datamunge_stats_tree_predict(t, 3, &xl, 1, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_stats_tree_predict(t, 3, &xr, 1, &v));
  CHECK(v == 4);
  CHECK_STATUS(datamunge_stats_tree_predict(t, 3, &xr, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree_predict: feature index outside the observation");
  CHECK_STATUS(datamunge_stats_cost_complexity_path(t, 0, &path), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree pruning: empty tree");
  t[0].right = 7;
  CHECK_STATUS(datamunge_stats_cost_complexity_path(t, 3, &path), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree pruning: malformed tree");
  t[0].right = 0; /* a cycle */
  t[0].left = 0;
  CHECK_STATUS(datamunge_stats_tree_predict(t, 3, &xr, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tree_predict: tree has a cycle");
}

static void test_cv(void) {
  datamunge_stats_BinaryTreeNode t[3];
  const double xs[4] = {-1, -1, 1, 1}, y[4] = {0, 0, 4, 4};
  const size_t fold[4] = {0, 1, 0, 1};
  datamunge_cvec_f64 rows[4];
  datamunge_stats_CostComplexityCV cv;
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;
  size_t i, leaves[2];
  double risk[2];
  make_tree(t);
  for (i = 0; i < 4; ++i) rows[i] = datamunge_cvec_f64_of(&xs[i], 1);
  CHECK_OK(datamunge_stats_cross_validate_cost_complexity(t, 3, fit_same, t, rows, 4, y, 4, fold, 4, &cv));
  CHECK(cv.path.n_steps == 2);
  CHECK(cv.alpha[0] == 0 && isinf(cv.alpha[1]));
  CHECK(cv.cv_error[0] == 0 && cv.cv_error[1] == 4 && cv.cv_se[1] == 0);
  CHECK(cv.root_error == 4 && !cv.classification && cv.best == 0 && cv.one_se == 0);
  for (i = 0; i < 2; ++i) leaves[i] = cv.path.steps[i].leaves, risk[i] = cv.path.steps[i].risk;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_cost_complexity(&b, leaves, risk, 2, cv.alpha, 2, cv.cv_error, 2, cv.cv_se, 2,
                                                cv.root_error, cv.classification, cv.best, cv.one_se));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 7 && view.n_ablines == 2);
  CHECK(view.subtitle.size > 0 && memcmp(view.subtitle.data, "minimum: 2 leaves", 17) == 0);
  CHECK_STATUS(datamunge_stats_plot_cost_complexity(&b, leaves, risk, 0, cv.alpha, 2, cv.cv_error, 2, cv.cv_se, 2,
                                                    1, false, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_cost_complexity: empty result");
  CHECK_STATUS(datamunge_stats_plot_cost_complexity(&b, leaves, risk, 2, cv.alpha, 2, cv.cv_error, 2, cv.cv_se, 2,
                                                    1, false, 2, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_CostComplexityCV_clear(&cv);
  CHECK_STATUS(datamunge_stats_cross_validate_cost_complexity(t, 3, fit_fail, t, rows, 4, y, 4, fold, 4, &cv),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "fit failed");
  CHECK_STATUS(datamunge_stats_cross_validate_cost_complexity(t, 3, fit_same, t, rows, 3, y, 4, fold, 4, &cv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cross_validate_cost_complexity: sizes do not match");
  {
    const size_t one[4] = {0, 0, 0, 0}, gap[4] = {0, 2, 0, 2};
    CHECK_STATUS(datamunge_stats_cross_validate_cost_complexity(t, 3, fit_same, t, rows, 4, y, 4, one, 4, &cv),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "cross_validate_cost_complexity: need at least two folds");
    CHECK_STATUS(datamunge_stats_cross_validate_cost_complexity(t, 3, fit_same, t, rows, 4, y, 4, gap, 4, &cv),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "cross_validate_cost_complexity: empty fold");
  }
}

int main(void) {
  test_path();
  test_cv();
  return check_finish();
}
