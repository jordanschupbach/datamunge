/** @file knn_regressor_test.c
 *  @brief Checks native fitting, neighbour ties, predictions, and leave-one-out regression metrics.
 */
#include <datamunge/stats/knn_regressor.h>

#include "../check.h"

/** @brief Exercises strided training, query and output rows. */
static void test_numeric_regression(void) {
  const double x[] = {0, 99, 1, 99, 4}, y[] = {2, 99, 3, 99, 8};
  const datamunge_stats_KNNRegressor model = {
      {x, 3, 1, 2, 1}, {y, 3, 2}, {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, false, false}};
  double mean, scale, ss, multiplier;
  const datamunge_stats_KNNRegressorScaling scaling = {1, &mean, &scale, &ss, &multiplier};
  double fitted[] = {-1, 99, -1, 99, -1};
  CHECK_OK(datamunge_stats_KNNRegressor_fit(&model, scaling, (datamunge_vec_f64){fitted, 3, 2}));
  CHECK(mean == 0 && scale == 1 && ss == 0 && multiplier == 1);
  CHECK(fitted[0] == 3 && fitted[2] == 2 && fitted[4] == 3 && fitted[1] == 99 && fitted[3] == 99);

  double r_squared, rmse, path[] = {-1, 99, -1};
  CHECK_OK(datamunge_stats_KNNRegressor_r_squared(model.response, (datamunge_cvec_f64){fitted, 3, 2}, &r_squared));
  CHECK_OK(datamunge_stats_KNNRegressor_rmse(model.response, (datamunge_cvec_f64){fitted, 3, 2}, &rmse));
  CHECK_NEAR(r_squared, -19.0 / 62, 1e-15);
  CHECK(rmse == 3);
  const datamunge_stats_KNNRegressorLooScaling loo = {1, &mean, &scale, &ss};
  CHECK_OK(datamunge_stats_KNNRegressor_loo_rmse_path(&model, loo, 9, (datamunge_vec_f64){path, 2, 2}));
  CHECK(path[0] == 3 && path[1] == 99);
  CHECK_NEAR(path[2], sqrt(15.5), 1e-15);

  const double query[] = {.5, 2.5};
  const datamunge_cmat_f64 q = {query + 1, 2, 1, -1, 1};
  const datamunge_cvec_f64 mult = datamunge_cvec_f64_of(&multiplier, 1);
  double prediction[2], distance[2] = {0};
  size_t index[2] = {99, 99};
  const datamunge_stats_KNNNeighborOutput neighbors[] = {
      {datamunge_vec_sz_of(index, 1), datamunge_vec_f64_of(distance, 1)},
      {datamunge_vec_sz_of(index + 1, 1), datamunge_vec_f64_of(distance + 1, 1)}};
  CHECK_OK(datamunge_stats_KNNRegressor_predict(&model, mult, q, datamunge_vec_f64_of(prediction, 2)));
  CHECK_OK(datamunge_stats_KNNRegressor_kneighbors(&model, mult, q, neighbors, 2));
  CHECK(prediction[0] == 3 && prediction[1] == 2);
  CHECK(index[0] == 1 && index[1] == 0 && distance[0] == 1.5 && distance[1] == .5);
}

/** @brief Checks standardized weighted Manhattan predictions against their two chosen neighbours. */
static void test_weighted(void) {
  const double x[] = {0, 1, 3, 1, 8, 1};
  const double y[] = {1, 5, 9};
  const datamunge_stats_KNNRegressor model = {datamunge_cmat_f64_of(x, 3, 2), datamunge_cvec_f64_of(y, 3),
      {2, DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN, true, true}};
  double fitted[3], mean[2], scale[2], ss[2], multipliers[2];
  const datamunge_stats_KNNRegressorScaling scaling = {2, mean, scale, ss, multipliers};
  CHECK_OK(datamunge_stats_KNNRegressor_fit(&model, scaling, datamunge_vec_f64_of(fitted, 3)));
  CHECK(mean[1] == 1 && scale[1] == 1 && ss[1] == 0 && multipliers[1] == 1);
  CHECK(multipliers[0] == 1 / scale[0]);
  const double xq[] = {2, 1}, strided[] = {multipliers[0], -1, multipliers[1]};
  const datamunge_cmat_f64 query = datamunge_cmat_f64_of(xq, 1, 2);
  const datamunge_cvec_f64 mult = {strided, 2, 2};
  double prediction, distance[2];
  size_t index[2];
  const datamunge_stats_KNNNeighborOutput neighbors = {datamunge_vec_sz_of(index, 2), datamunge_vec_f64_of(distance, 2)};
  CHECK_OK(datamunge_stats_KNNRegressor_kneighbors(&model, mult, query, &neighbors, 1));
  CHECK(index[0] == 1 && index[1] == 0);
  CHECK(distance[0] == multipliers[0] && distance[1] == 2 * multipliers[0]);
  CHECK_OK(datamunge_stats_KNNRegressor_predict(&model, mult, query, datamunge_vec_f64_of(&prediction, 1)));
  const double a = 1 / (distance[0] + 1e-12), b = 1 / (distance[1] + 1e-12);
  CHECK_NEAR(prediction, (5 * a + b) / (a + b), 1e-15);
}

/** @brief Covers singleton fitting, zero predictors, and invalid dimensions. */
static void test_edges(void) {
  const double y = 1;
  const datamunge_stats_KNNRegressor model = {{NULL, 1, 0, 0, 1}, {&y, 1, 1},
      {3, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, true, true}};
  const datamunge_stats_KNNRegressorScaling scaling = {0};
  const datamunge_cvec_f64 mult = {NULL, 0, 1};
  const datamunge_vec_f64 empty = {NULL, 0, 1};
  double result;
  CHECK_OK(datamunge_stats_KNNRegressor_fit(&model, scaling, datamunge_vec_f64_of(&result, 1)));
  CHECK(isnan(result) && !signbit(result));
  const datamunge_stats_KNNRegressorLooScaling loo = {0};
  CHECK_OK(datamunge_stats_KNNRegressor_loo_rmse_path(&model, loo, 9, empty));
  CHECK_STATUS(datamunge_stats_KNNRegressor_loo_rmse_path(&model, loo, 0, empty), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KNNRegressor::loo_rmse_path: max_k must be at least 1");
  CHECK_OK(datamunge_stats_KNNRegressor_predict(&model, mult, model.predictors, datamunge_vec_f64_of(&result, 1)));
  CHECK(result == 1);
  CHECK_STATUS(datamunge_stats_KNNRegressor_predict(&model, mult, datamunge_cmat_f64_of(&y, 1, 1),
      datamunge_vec_f64_of(&result, 1)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(result == 1);
}

/** @brief Runs the native k-NN regression checks. */
int main(void) {
  test_numeric_regression();
  test_weighted();
  test_edges();
  return check_finish();
}
