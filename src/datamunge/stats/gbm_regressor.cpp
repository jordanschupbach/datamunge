/// @file gbm_regressor.cpp
/// @brief Formula adaptation, weak learner wrappers, and presentation for a native ensemble.
#include <datamunge/stats/gbm_regressor.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/stats/regression_plots.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Local adapters for native views and synthetic predictor names.
namespace {

/// @brief Formats a summary statistic with the stream locale.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Borrows a dense row-major numeric design.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Produces the formula used by every residual tree.
std::string predictor_formula(std::size_t p) {
    std::ostringstream oss;
    oss << "y ~ x0";
    for (std::size_t j = 1; j < p; ++j) oss << " + x" << j;
    return oss.str();
}

} // namespace

GBMRegressor::GBMRegressor(const dstruct::DataFrame& data, const std::string& formula, GBMRegressorOptions options)
    : formula_(formula) {
    options_ = options;
    fit(data);
}

void GBMRegressor::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_GBMRegressorOptions opts{options_.n_trees, options_.learning_rate, options_.max_depth,
        options_.min_samples_split, options_.min_samples_leaf, options_.subsample, options_.seed};
    base::check(datamunge_stats_GBMRegressorOptions_check(&opts));
    design_ = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    auto dm = design_.build_matrix(data, /*require_response=*/true);
    datamunge_stats_GBMRegressor* ptr = nullptr;
    base::check(datamunge_stats_GBMRegressor_create(matrix_view(dm.X), base::cview(dm.y), &opts, &ptr));
    model_ = std::shared_ptr<const datamunge_stats_GBMRegressor>(ptr, datamunge_stats_GBMRegressor_free);
    const auto fit = datamunge_stats_GBMRegressor_view(model_.get());
    initial_prediction_ = fit.initial_prediction;
    fitted_.assign(fit.fitted.data, fit.fitted.data + fit.fitted.size);
    training_deviance_.assign(fit.training_deviance.data, fit.training_deviance.data + fit.training_deviance.size);
    observations_ = fit.fitted.size;
    predictor_names_ = design_.coefficient_names;
    training_y_ = std::move(dm.y);

    // Every residual tree uses the same synthetic numeric schema.
    dstruct::DataFrame schema;
    schema.add_column("y", std::vector<double>{});
    for (std::size_t j = 0; j < fit.predictors; ++j)
        schema.add_column("x" + std::to_string(j), std::vector<double>{});
    const Formula tree_formula(predictor_formula(fit.predictors));
    const auto tree_design = tree_formula.resolve(schema, ResponseKind::Numeric, /*force_no_intercept=*/true);
    const DecisionTreeRegressorOptions tree_options{.max_depth = options_.max_depth,
        .min_samples_split = options_.min_samples_split, .min_samples_leaf = options_.min_samples_leaf};
    trees_.reserve(opts.n_trees);
    for (std::size_t round = 0; round < opts.n_trees; ++round) {
        const auto* tree = datamunge_stats_GBMRegressor_tree(model_.get(), round);
        trees_.push_back(DecisionTreeRegressor(tree_formula, tree_design, tree_options,
            std::shared_ptr<const datamunge_stats_DecisionTreeRegressor>(model_, tree)));
    }
}

std::vector<double> GBMRegressor::feature_importance() const {
    std::vector<double> out(predictor_names_.size());
    if (model_) base::check(datamunge_stats_GBMRegressor_feature_importance(model_.get(), base::view(out)));
    return out;
}

double GBMRegressor::r_squared() const {
    return datamunge_stats_GBMRegressor_diagnostics(model_.get()).r_squared;
}

double GBMRegressor::rmse() const {
    return datamunge_stats_GBMRegressor_diagnostics(model_.get()).rmse;
}

std::string GBMRegressor::summary() const {
    std::ostringstream out;
    out << "Call:\ngbm(formula = " << formula_.text() << ", n_trees = " << options_.n_trees << ", learning_rate = "
        << format_stat(options_.learning_rate, 3) << ", max_depth = " << options_.max_depth << ")\n\n";

    out << "Feature importance:\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nR-squared: " << format_stat(r_squared(), 4) << "\n";
    out << "RMSE: " << format_stat(rmse(), 4) << "  (" << observations_ << " observations)\n";
    if (!training_deviance_.empty())
        out << "Training MSE: " << format_stat(training_deviance_.front(), 4) << " (round 1) -> "
            << format_stat(training_deviance_.back(), 4) << " (round " << training_deviance_.size() << ")\n";

    return out.str();
}

void GBMRegressor::print_summary(std::ostream& os) const { os << summary(); }

void GBMRegressor::print_summary() const { print_summary(std::cout); }

std::vector<double> GBMRegressor::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "GBMRegressor::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    std::vector<double> compact(dm.X.rows(), initial_prediction_);
    if (model_) base::check(datamunge_stats_GBMRegressor_predict(model_.get(), matrix_view(dm.X), base::view(compact)));
    std::vector<double> result(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) result[dm.used_row_indices[i]] = compact[i];
    return result;
}

std::vector<std::vector<double>> GBMRegressor::staged_predict(const dstruct::DataFrame& newdata, const std::vector<std::size_t>& rounds) const {
    for (auto r : rounds)
        if (r > trees_.size()) throw std::invalid_argument("GBMRegressor::staged_predict: round count above n_trees()");
    design_.validate_categorical_levels(newdata, "GBMRegressor::staged_predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    const std::size_t n = dm.X.rows();
    if (n && rounds.size() > std::vector<double>().max_size() / n)
        throw std::length_error("GBMRegressor::staged_predict: output is too large");
    std::vector<double> compact(rounds.size() * n, initial_prediction_);
    if (model_) base::check(datamunge_stats_GBMRegressor_staged_predict(model_.get(), matrix_view(dm.X),
        datamunge_cvec_sz_of(rounds.data(), rounds.size()), datamunge_mat_f64_of(compact.data(), rounds.size(), n)));
    std::vector<std::vector<double>> out(rounds.size(),
        std::vector<double>(newdata.nrows(), std::numeric_limits<double>::quiet_NaN()));
    for (std::size_t s = 0; s < rounds.size(); ++s)
        for (std::size_t i = 0; i < n; ++i) out[s][dm.used_row_indices[i]] = compact[s * n + i];
    return out;
}

graphics::RPlot GBMRegressor::plot_predicted_vs_actual() const {
    return stats::plot_predicted_vs_actual(training_y_, fitted_, {.title = "Predicted vs Actual", .x_label = "Actual", .y_label = "Predicted"});
}

graphics::RPlot GBMRegressor::plot_residuals_vs_fitted() const {
    return stats::plot_residuals_vs_fitted(training_y_, fitted_, {.title = "Residuals vs Fitted", .x_label = "Fitted values", .y_label = "Residuals"});
}

graphics::RPlot GBMRegressor::plot_training_deviance() const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_GBMRegressor_plot_training_deviance(model_.get(), builder.c()));
    return plot;
}


graphics::RPlot GBMRegressor::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout GBMRegressor::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance(), plot_training_deviance()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
