/// @file knn_regressor.cpp
/// @brief Formula, DataFrame and plot adapters for native k-NN regression.

#include <datamunge/stats/knn_regressor.hpp>
#include <datamunge/stats/knn_regressor.h>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/regression_plots.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief Formats @p v with fixed @p precision ("NaN" for NaN).
/// @param v          Value.
/// @param precision  Digits after the point.
/// @return The text.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Borrows the training sample and translates C++ options for a native call.
datamunge_stats_KNNRegressor native_model(const linalg::DenseMatrix<double>& predictors,
    const std::vector<double>& response, const KNNRegressorOptions& options) {
    const auto metric = options.metric == DistanceMetric::Euclidean
        ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
    return {detail::knn_view(predictors), base::cview(response),
        {options.k, metric, options.weighted, options.standardize}};
}

} // namespace

KNNRegressor::KNNRegressor(const dstruct::DataFrame& data, const std::string& formula, KNNRegressorOptions options)
    : formula_(formula), options_(options) {
    fit(data);
}

void KNNRegressor::fit(const dstruct::DataFrame& data) {
    if (options_.k == 0) throw std::invalid_argument("KNNRegressor: k must be at least 1");

    design_       = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    auto dm = design_.build_matrix(data, /*require_response=*/true);
    predictor_names_ = design_.coefficient_names;
    observations_ = dm.X.rows();
    training_X_ = std::move(dm.X);
    training_y_ = std::move(dm.y);

    const std::size_t p = training_X_.cols();
    scaling_.mean.resize(p);
    scaling_.scale.resize(p);
    scaling_.ss.resize(p);
    multipliers_.resize(p);
    fitted_.resize(observations_);
    const auto model = native_model(training_X_, training_y_, options_);
    const datamunge_stats_KNNRegressorScaling scaling{
        p, scaling_.mean.data(), scaling_.scale.data(), scaling_.ss.data(), multipliers_.data()};
    base::check(datamunge_stats_KNNRegressor_fit(&model, scaling, datamunge_vec_f64_of(fitted_.data(), fitted_.size())));
}

std::vector<double> KNNRegressor::loo_rmse_path(std::size_t max_k) const {
    const auto model = native_model(training_X_, training_y_, options_);
    const datamunge_stats_KNNRegressorLooScaling scaling{
        training_X_.cols(), scaling_.mean.data(), scaling_.scale.data(), scaling_.ss.data()};
    std::vector<double> result(std::min(max_k, observations_ - 1));
    base::check(datamunge_stats_KNNRegressor_loo_rmse_path(&model, scaling, max_k,
        datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

KNNNeighbors KNNRegressor::kneighbors(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "KNNRegressor::kneighbors");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    KNNNeighbors result;
    result.index.resize(newdata.nrows());
    result.distance.resize(newdata.nrows());
    const std::size_t k = std::min(options_.k, observations_);
    std::vector<datamunge_stats_KNNNeighborOutput> out;
    out.reserve(dm.used_row_indices.size());
    for (const auto row : dm.used_row_indices) {
        auto& index = result.index[row];
        auto& distance = result.distance[row];
        index.resize(k);
        distance.resize(k);
        out.push_back({datamunge_vec_sz_of(index.data(), k), datamunge_vec_f64_of(distance.data(), k)});
    }
    const auto model = native_model(training_X_, training_y_, options_);
    base::check(datamunge_stats_KNNRegressor_kneighbors(&model, base::cview(multipliers_), detail::knn_view(dm.X),
        out.data(), out.size()));
    return result;
}

double KNNRegressor::r_squared() const {
    double result;
    base::check(datamunge_stats_KNNRegressor_r_squared(base::cview(training_y_), base::cview(fitted_), &result));
    return result;
}

double KNNRegressor::rmse() const {
    double result;
    base::check(datamunge_stats_KNNRegressor_rmse(base::cview(training_y_), base::cview(fitted_), &result));
    return result;
}

std::string KNNRegressor::summary() const {
    std::ostringstream out;
    out << "Call:\nknn(formula = " << formula_.text() << ", k = " << options_.k << ", metric = "
        << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan")
        << ", weighted = " << (options_.weighted ? "true" : "false") << ")\n\n";

    out << "Leave-one-out R-squared: " << format_stat(r_squared(), 4) << "\n";
    out << "Leave-one-out RMSE: " << format_stat(rmse(), 4) << "  (" << observations_ << " observations)\n";

    return out.str();
}

void KNNRegressor::print_summary(std::ostream& os) const { os << summary(); }

void KNNRegressor::print_summary() const { print_summary(std::cout); }

std::vector<double> KNNRegressor::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "KNNRegressor::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);

    const auto model = native_model(training_X_, training_y_, options_);
    std::vector<double> predictions(dm.used_row_indices.size());
    base::check(datamunge_stats_KNNRegressor_predict(&model, base::cview(multipliers_), detail::knn_view(dm.X),
        datamunge_vec_f64_of(predictions.data(), predictions.size())));
    if (predictions.size() == newdata.nrows()) return predictions;

    std::vector<double> result(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < predictions.size(); ++i) result[dm.used_row_indices[i]] = predictions[i];
    return result;
}

graphics::RPlot KNNRegressor::plot_predicted_vs_actual() const {
    return stats::plot_predicted_vs_actual(training_y_, fitted_, {.title = "Predicted vs Actual (leave-one-out)", .x_label = "Actual", .y_label = "Predicted"});
}

graphics::RPlot KNNRegressor::plot_residuals_vs_fitted() const {
    return stats::plot_residuals_vs_fitted(training_y_, fitted_, {.title = "Residuals vs Fitted (leave-one-out)", .x_label = "Fitted values", .y_label = "Residuals"});
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout KNNRegressor::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
