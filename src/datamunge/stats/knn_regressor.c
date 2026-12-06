/** @file knn_regressor.c
 *  @brief Numeric k-NN regression, leave-one-out paths, and fit metrics.
 */
#include <datamunge/stats/knn_regressor.h>

#include <datamunge/base/alloc.h>
#include <math.h>

#include "detail/knn_search.h"

/** @brief Validates the numeric training sample and the requested neighbour count. */
static datamunge_status check_model(const datamunge_stats_KNNRegressor* model) {
  if (!model) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: missing model");
  if (!model->options.k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: k must be at least 1");
  if (!model->predictors.rows || (model->predictors.cols && !model->predictors.data) ||
      model->response.size != model->predictors.rows || !model->response.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: nonempty aligned predictors and response required");
  return DATAMUNGE_OK;
}

/** @brief Checks the multiplication factors and the shape of a query matrix. */
static datamunge_status check_query(const datamunge_stats_KNNRegressor* model, datamunge_cvec_f64 multipliers,
    datamunge_cmat_f64 query) {
  DATAMUNGE_TRY(check_model(model));
  const size_t p = model->predictors.cols;
  if (multipliers.size != p || (p && !multipliers.data) || query.cols != p || (p && query.rows && !query.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: query and scaling must match the training features");
  return DATAMUNGE_OK;
}

/** @brief Checks the feature buffers used by fitting or leave-one-out scaling. */
static datamunge_status check_scaling(size_t p, datamunge_stats_KNNRegressorScaling scaling) {
  if (scaling.size < p || (p && (!scaling.mean || !scaling.scale || !scaling.ss || !scaling.multipliers)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: insufficient scaling buffers");
  return DATAMUNGE_OK;
}

/** @brief Reports a failed scratch allocation for regression. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "KNNRegressor: out of memory");
}

/** @brief Predicts one raw query by accumulating neighbours in their ranked order. */
static double predict_one(const datamunge_stats_KNNRegressor* model, datamunge_stats_KnnSearch* search,
    datamunge_cvec_f64 query, datamunge_cvec_f64 multipliers, size_t exclude) {
  const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(search, model->predictors, query,
      model->options.metric, model->options.k, multipliers, exclude);
  double weighted_sum = 0, weight_total = 0;
  for (size_t i = 0; i < ranked.count; ++i) {
    const size_t row = ranked.rows[i];
    const double w = datamunge_stats_detail_knn_weight(ranked.distance[row], model->options.weighted);
    weighted_sum += w * datamunge_cvec_f64_get(model->response, row);
    weight_total += w;
  }
  return weight_total > 0 ? weighted_sum / weight_total : copysign(NAN, 1.0);
}

/** @brief Reuses the existing per-feature downdate for one excluded training row. */
static void loo_scale(const datamunge_stats_KNNRegressor* model, datamunge_stats_KNNRegressorLooScaling s,
    size_t row, double* mult) {
  datamunge_stats_detail_knn_loo_multipliers(s.mean, s.scale, s.ss, model->predictors, row, model->options.standardize, mult);
}

datamunge_status datamunge_stats_KNNRegressor_fit(const datamunge_stats_KNNRegressor* model,
    datamunge_stats_KNNRegressorScaling scaling, datamunge_vec_f64 fitted) {
  DATAMUNGE_TRY(check_model(model));
  const datamunge_cmat_f64 x = model->predictors;
  DATAMUNGE_TRY(check_scaling(x.cols, scaling));
  if (fitted.size < x.rows || !fitted.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: insufficient fitted output");
  double* mult = datamunge_calloc(x.cols, sizeof(*mult));
  if (!mult) return no_memory();
  datamunge_stats_KnnSearch search;
  const datamunge_status status = datamunge_stats_knn_search_init(x.rows, &search);
  if (status == DATAMUNGE_OK) {
    datamunge_stats_detail_knn_scaling(x, model->options.standardize, scaling.mean, scaling.scale, scaling.ss);
    datamunge_stats_detail_knn_multipliers(scaling.scale, x.cols, scaling.multipliers);
    const datamunge_stats_KNNRegressorLooScaling view = {scaling.size, scaling.mean, scaling.scale, scaling.ss};
    for (size_t i = 0; i < x.rows; ++i) {
      loo_scale(model, view, i, mult);
      *datamunge_vec_f64_at(fitted, i) = predict_one(model, &search, datamunge_stats_knn_row_view(x, i), datamunge_cvec_f64_of(mult, x.cols), i);
    }
    datamunge_stats_knn_search_clear(&search);
  }
  datamunge_free(mult);
  return status;
}

datamunge_status datamunge_stats_KNNRegressor_predict(const datamunge_stats_KNNRegressor* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, datamunge_vec_f64 out) {
  DATAMUNGE_TRY(check_query(model, multipliers, query));
  if (out.size < query.rows || (query.rows && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor::predict: insufficient output");
  if (!query.rows) return DATAMUNGE_OK;
  datamunge_stats_KnnSearch search;
  DATAMUNGE_TRY(datamunge_stats_knn_search_init(model->predictors.rows, &search));
  for (size_t i = 0; i < query.rows; ++i)
    *datamunge_vec_f64_at(out, i) = predict_one(model, &search, datamunge_stats_knn_row_view(query, i), multipliers, SIZE_MAX);
  datamunge_stats_knn_search_clear(&search);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNRegressor_kneighbors(const datamunge_stats_KNNRegressor* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, const datamunge_stats_KNNNeighborOutput* out,
    size_t output_count) {
  DATAMUNGE_TRY(check_query(model, multipliers, query));
  return datamunge_stats_knn_neighbors(model->predictors, query, model->options.metric, model->options.k,
      multipliers, out, output_count, "KNNRegressor::kneighbors");
}

datamunge_status datamunge_stats_KNNRegressor_loo_rmse_path(const datamunge_stats_KNNRegressor* model,
    datamunge_stats_KNNRegressorLooScaling scaling, size_t max_k, datamunge_vec_f64 out) {
  if (!max_k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor::loo_rmse_path: max_k must be at least 1");
  DATAMUNGE_TRY(check_model(model));
  const datamunge_cmat_f64 x = model->predictors;
  if (scaling.size < x.cols || (x.cols && (!scaling.mean || !scaling.scale || !scaling.ss)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: insufficient scaling buffers");
  if (max_k >= x.rows) max_k = x.rows - 1;
  if (out.size < max_k || (max_k && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor::loo_rmse_path: insufficient output");
  if (!max_k) return DATAMUNGE_OK;
  double* mult = datamunge_calloc(x.cols, sizeof(*mult));
  if (!mult) return no_memory();
  datamunge_stats_KnnSearch search;
  const datamunge_status status = datamunge_stats_knn_search_init(x.rows, &search);
  if (status == DATAMUNGE_OK) {
    for (size_t k = 0; k < max_k; ++k) *datamunge_vec_f64_at(out, k) = 0;
    for (size_t i = 0; i < x.rows; ++i) {
      loo_scale(model, scaling, i, mult);
      const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(&search, x, datamunge_stats_knn_row_view(x, i),
          model->options.metric, max_k, datamunge_cvec_f64_of(mult, x.cols), i);
      double sum = 0, total = 0;
      const double observed = datamunge_cvec_f64_get(model->response, i);
      for (size_t k = 0; k < ranked.count; ++k) {
        const size_t row = ranked.rows[k];
        const double w = datamunge_stats_detail_knn_weight(ranked.distance[row], model->options.weighted);
        sum += w * datamunge_cvec_f64_get(model->response, row);
        total += w;
        const double residual = observed - sum / total;
        *datamunge_vec_f64_at(out, k) += residual * residual;
      }
    }
    for (size_t k = 0; k < max_k; ++k) {
      double* error = datamunge_vec_f64_at(out, k);
      *error = sqrt(*error / (double)x.rows);
    }
    datamunge_stats_knn_search_clear(&search);
  }
  datamunge_free(mult);
  return status;
}

/** @brief Validates the aligned inputs shared by the two fitted metrics. */
static datamunge_status check_metric(datamunge_cvec_f64 y, datamunge_cvec_f64 fitted, const double* out) {
  if (!out || !y.size || y.size != fitted.size || !y.data || !fitted.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNRegressor: nonempty aligned responses and fitted values required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNRegressor_r_squared(datamunge_cvec_f64 y, datamunge_cvec_f64 fitted, double* out) {
  DATAMUNGE_TRY(check_metric(y, fitted, out));
  double mean = 0;
  for (size_t i = 0; i < y.size; ++i) mean += datamunge_cvec_f64_get(y, i);
  mean /= (double)y.size;
  double tss = 0, rss = 0;
  for (size_t i = 0; i < y.size; ++i) {
    const double observed = datamunge_cvec_f64_get(y, i);
    const double centered = observed - mean, residual = observed - datamunge_cvec_f64_get(fitted, i);
    tss += centered * centered;
    rss += residual * residual;
  }
  *out = tss > 0 ? 1 - rss / tss : 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNRegressor_rmse(datamunge_cvec_f64 y, datamunge_cvec_f64 fitted, double* out) {
  DATAMUNGE_TRY(check_metric(y, fitted, out));
  double sse = 0;
  for (size_t i = 0; i < y.size; ++i) {
    const double residual = datamunge_cvec_f64_get(y, i) - datamunge_cvec_f64_get(fitted, i);
    sse += residual * residual;
  }
  *out = sqrt(sse / (double)y.size);
  return DATAMUNGE_OK;
}
