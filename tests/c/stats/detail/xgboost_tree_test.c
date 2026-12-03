/* C tests for stats/detail/xgboost_tree (exact-gain splits, constraints, handles). */
#include <datamunge/stats/detail/xgboost_tree.h>

#include "../../check.h"

#include <math.h>

static datamunge_stats_XGBoostTreeOptions defaults(void) {
  datamunge_stats_XGBoostTreeOptions o = {6, 1.0, 0.0, 0.0, 1.0, 1, 1.0, 0, NULL, 0, NULL, NULL, 0};
  return o;
}

int main(void) {
  /* One column; the gradient changes sign at x = 2.5, unit hessians. */
  const double x[] = {0, 1, 2, 3, 4, 5};
  const double g[] = {1, 1, 1, -1, -1, -1}, h[] = {1, 1, 1, 1, 1, 1};
  datamunge_stats_XGBoostTree* t = NULL;
  CHECK_OK(datamunge_stats_XGBoostTree_create(&t));
  CHECK(datamunge_stats_XGBoostTree_node_count(t) == 0);
  double pred[6];
  CHECK_STATUS(datamunge_stats_XGBoostTree_predict(t, datamunge_cmat_f64_of(x, 6, 1), pred), DATAMUNGE_LOGIC_ERROR);
  datamunge_stats_XGBoostTreeOptions o = defaults();
  o.max_depth = 1;
  CHECK_OK(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 6, h, 6, &o));
  CHECK(datamunge_stats_XGBoostTree_node_count(t) == 3);
  CHECK_OK(datamunge_stats_XGBoostTree_predict(t, datamunge_cmat_f64_of(x, 6, 1), pred));
  /* Left leaf: G = 3, H = 3, w = -3 / 4; right leaf +3 / 4. */
  CHECK(pred[0] == -.75 && pred[2] == -.75 && pred[3] == .75 && pred[5] == .75);
  datamunge_stats_BinaryTreeNode nodes[3];
  datamunge_stats_XGBoostTree_tree_nodes(t, nodes);
  CHECK(!nodes[0].leaf && nodes[0].threshold == 2.5 && nodes[0].depth == 0 && nodes[1].depth == 1);
  CHECK_NEAR(nodes[0].impurity, .5 * (9.0 / 4 + 9.0 / 4 - 0), 1e-15);
  double stat[2];
  CHECK_OK(datamunge_stats_XGBoostTree_feature_statistic(t, 2, 1, stat));
  CHECK(stat[0] == 1 && stat[1] == 0);
  CHECK_OK(datamunge_stats_XGBoostTree_feature_statistic(t, 1, 2, stat));
  CHECK(stat[0] == 6);
  CHECK_STATUS(datamunge_stats_XGBoostTree_feature_statistic(t, 0, 0, stat), DATAMUNGE_INVALID_ARGUMENT);
  /* Clone keeps the nodes. */
  datamunge_stats_XGBoostTree* c = NULL;
  CHECK_OK(datamunge_stats_XGBoostTree_clone(t, &c));
  CHECK(datamunge_stats_XGBoostTree_node_count(c) == 3);
  datamunge_stats_XGBoostTree_free(c);
  /* A non-increasing constraint forbids the only useful split. */
  const int dec[] = {-1};
  o.monotone = dec, o.monotone_size = 1;
  CHECK_OK(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 6, h, 6, &o));
  CHECK(datamunge_stats_XGBoostTree_node_count(t) == 1);
  /* Gamma above the gain keeps a single leaf. */
  o = defaults();
  o.gamma = 10;
  CHECK_OK(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 6, h, 6, &o));
  CHECK(datamunge_stats_XGBoostTree_node_count(t) == 1);
  /* Errors leave the tree empty. */
  o = defaults();
  o.monotone = dec, o.monotone_size = 2;
  CHECK_STATUS(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 6, h, 6, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "XGBoostTree: monotone constraints need one entry per column");
  CHECK(datamunge_stats_XGBoostTree_node_count(t) == 0);
  o = defaults();
  const size_t cols[] = {3}, sizes[] = {1};
  o.interaction_columns = cols, o.interaction_group_sizes = sizes, o.interaction_group_count = 1;
  CHECK_STATUS(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 6, h, 6, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "XGBoostTree: interaction group column out of range");
  o = defaults();
  CHECK_STATUS(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x, 6, 1), g, 5, h, 6, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "XGBoostTree: gradient and hessian need one entry per row");
  /* Column subsampling keeps at least one column. */
  const double x2[] = {0, 9, 1, 9, 2, 9, 3, 9, 4, 9, 5, 9};
  o.colsample_bytree = .1;
  CHECK_OK(datamunge_stats_XGBoostTree_fit(t, datamunge_cmat_f64_of(x2, 6, 2), g, 6, h, 6, &o));
  CHECK(datamunge_stats_XGBoostTree_node_count(t) >= 1);
  datamunge_stats_XGBoostTree_free(t);
  datamunge_stats_XGBoostTree_free(NULL);
  return check_finish();
}
