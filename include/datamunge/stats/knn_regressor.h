/** @file knn_regressor.h
 *  @brief k-nearest-neighbour regression on numeric predictor matrices.
 *
 *  Caller-owned result slots must be distinct and must not overlap the inputs.
 *  C++: datamunge/stats/knn_regressor.hpp handles formula and DataFrame design.
 */
#ifndef DATAMUNGE_STATS_KNN_REGRESSOR_H
#define DATAMUNGE_STATS_KNN_REGRESSOR_H

#include <stdbool.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Numeric nearest-neighbour regression settings. */
typedef struct datamunge_stats_KNNRegressorOptions {
  size_t k;                             /**< Requested neighbour count, at least one. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan on the scaled features. */
  bool weighted;                        /**< Use inverse-distance weights if true, uniform weights otherwise. */
  bool standardize;                     /**< Use population standard deviations to scale distances. */
} datamunge_stats_KNNRegressorOptions;

/** @brief Borrows a numeric training sample and its prediction settings. */
typedef struct datamunge_stats_KNNRegressor {
  datamunge_cmat_f64 predictors;               /**< One complete observation per row. */
  datamunge_cvec_f64 response;                 /**< One numeric response per row, in the same order. */
  datamunge_stats_KNNRegressorOptions options; /**< Distance, scaling and weighting settings. */
} datamunge_stats_KNNRegressor;

/** @brief Borrowed, caller-owned buffers of the fitted feature scaling. */
typedef struct datamunge_stats_KNNRegressorScaling {
  size_t size;         /**< Available elements in each of the four buffers. */
  double* mean;        /**< Predictor means. */
  double* scale;       /**< Population scales (1 for constant columns). */
  double* ss;          /**< Centred sums of squares used to remove one row at a time. */
  double* multipliers; /**< Inverse scales used for prediction. */
} datamunge_stats_KNNRegressorScaling;

/** @brief Computes feature scaling and predicts each training row with it excluded.
 *
 *  Leave-one-out scaling removes the excluded row when at least two rows remain.
 *  A singleton sample has a NaN fitted value. Tied distances use training-row order.
 *
 *  @param model Borrowed training sample and prediction settings.
 *  @param scaling Caller-owned buffers, each with room for one value per feature.
 *  @param fitted One output slot per response, in input order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 4}, y[] = {2, 3, 8};
 *  double fitted[3], mean[1], scale[1], ss[1], multiplier[1];
 *  const datamunge_stats_KNNRegressor model = {
 *    datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
 *    {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, false, false}};
 *  datamunge_stats_KNNRegressor_fit(&model, (datamunge_stats_KNNRegressorScaling){1, mean, scale, ss, multiplier},
 *    datamunge_vec_f64_of(fitted, 3)); // fitted = {3, 2, 3}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_fit(const datamunge_stats_KNNRegressor* model,
    datamunge_stats_KNNRegressorScaling scaling, datamunge_vec_f64 fitted);

/** @brief Predicts a complete matrix of query rows using the fitted training scales.
 *  @param model Borrowed training sample and prediction settings.
 *  @param multipliers One fitted inverse scale per feature, as returned by fit.
 *  @param query Numeric query matrix, with the training feature order.
 *  @param out Caller-owned output with room for each query row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double query[] = {1.25};
 *  double prediction;
 *  datamunge_stats_KNNRegressor_predict(&model, datamunge_cvec_f64_of(multiplier, 1),
 *    datamunge_cmat_f64_of(query, 1, 1), datamunge_vec_f64_of(&prediction, 1)); // prediction = 3
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_predict(const datamunge_stats_KNNRegressor* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, datamunge_vec_f64 out);

/** @brief Writes the k nearest training rows and their matching distances for each query.
 *  @param model Borrowed training sample and prediction settings.
 *  @param multipliers Fitted inverse scales.
 *  @param query Numeric query matrix, with the training feature order.
 *  @param out One output record per query, each with room for min(k, training rows) neighbours.
 *  @param output_count Number of output records available.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double query[] = {1.25};
 *  size_t row;
 *  double distance;
 *  const datamunge_stats_KNNNeighborOutput out = {datamunge_vec_sz_of(&row, 1), datamunge_vec_f64_of(&distance, 1)};
 *  datamunge_stats_KNNRegressor_kneighbors(&model, datamunge_cvec_f64_of(multiplier, 1),
 *    datamunge_cmat_f64_of(query, 1, 1), &out, 1); // row = 1, distance = 0.25
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_kneighbors(const datamunge_stats_KNNRegressor* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, const datamunge_stats_KNNNeighborOutput* out,
    size_t output_count);

/** @brief Read-only fitted information needed for leave-one-out scaling. */
typedef struct datamunge_stats_KNNRegressorLooScaling {
  size_t size;        /**< Available elements in each array. */
  const double* mean; /**< Fitted predictor means. */
  const double* scale; /**< Fitted population standard deviations. */
  const double* ss;   /**< Centred sums of squares. */
} datamunge_stats_KNNRegressorLooScaling;

/** @brief Calculates leave-one-out RMSE for all neighbour counts from one to max_k.
 *  @param model Borrowed training sample and prediction settings.
 *  @param scaling Fitted feature scaling.
 *  @param max_k Positive upper bound; reduced to training rows minus one.
 *  @param out Caller-owned view with room for min(max_k, training rows minus one) errors in order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double path[2];
 *  datamunge_stats_KNNRegressor_loo_rmse_path(&model, (datamunge_stats_KNNRegressorLooScaling){1, mean, scale, ss},
 *    2, datamunge_vec_f64_of(path, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_loo_rmse_path(const datamunge_stats_KNNRegressor* model,
    datamunge_stats_KNNRegressorLooScaling scaling, size_t max_k, datamunge_vec_f64 out);

/** @brief Calculates the leave-one-out coefficient of determination, with 1 for constant response.
 *  @param response Observed responses.
 *  @param fitted Aligned leave-one-out predictions.
 *  @param out Receives the score.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid views.
 *  @par Example
 *  @code
 *  double score;
 *  datamunge_stats_KNNRegressor_r_squared(model.response, datamunge_cvec_f64_of(fitted, 3), &score);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_r_squared(datamunge_cvec_f64 response,
    datamunge_cvec_f64 fitted, double* out);

/** @brief Calculates the leave-one-out root mean squared error.
 *  @param response Observed responses.
 *  @param fitted Aligned leave-one-out predictions.
 *  @param out Receives the error.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid views.
 *  @par Example
 *  @code
 *  double error;
 *  datamunge_stats_KNNRegressor_rmse(model.response, datamunge_cvec_f64_of(fitted, 3), &error);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNRegressor_rmse(datamunge_cvec_f64 response,
    datamunge_cvec_f64 fitted, double* out);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_KNN_REGRESSOR_H */
