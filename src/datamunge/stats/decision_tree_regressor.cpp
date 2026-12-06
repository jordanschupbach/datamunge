/// @file decision_tree_regressor.cpp
/// @brief Formula, DataFrame and presentation adapters for the native regression tree.
#include <datamunge/stats/decision_tree_regressor.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/stats/regression_plots.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/diagram.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Local adapters for resolved designs and formatting.
namespace {

/// @brief Formats a summary statistic with the stream locale.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Borrows the resolved dense design in row-major order.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

} // namespace

DecisionTreeRegressor::DecisionTreeRegressor(const dstruct::DataFrame& data, const std::string& formula,
                                             DecisionTreeRegressorOptions options)
    : formula_(formula) {
    fit(data, std::move(options));
}

DecisionTreeRegressor::DecisionTreeRegressor(const Formula& formula, const DesignInfo& design,
    DecisionTreeRegressorOptions options, std::shared_ptr<const datamunge_stats_DecisionTreeRegressor> tree)
    : formula_(formula), design_(design), options_(options), model_(std::move(tree)) {
    cache_training_results();
}

void DecisionTreeRegressor::cache_training_results() {
    predictor_names_ = design_.coefficient_names;
    const auto fitted = datamunge_stats_DecisionTreeRegressor_view(model_.get()).fitted;
    observations_ = fitted.size;
    fitted_values_.assign(fitted.data, fitted.data + fitted.size);
    const auto response = datamunge_stats_DecisionTreeRegressor_responses(model_.get());
    training_y_.assign(response.data, response.data + response.size);
}

void DecisionTreeRegressor::fit(const dstruct::DataFrame& data, DecisionTreeRegressorOptions options) {
    options_ = options;
    design_ = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    const auto dm = design_.build_matrix(data, /*require_response=*/true);
    const datamunge_stats_DecisionTreeRegressorOptions controls{
        options.max_depth, options.min_samples_split, options.min_samples_leaf,
        options.min_impurity_decrease, options.max_features, options.random_seed};
    datamunge_stats_DecisionTreeRegressor* tree = nullptr;
    base::check(datamunge_stats_DecisionTreeRegressor_create(matrix_view(dm.X), base::cview(dm.y), &controls, &tree));
    model_ = std::shared_ptr<const datamunge_stats_DecisionTreeRegressor>(tree,
                                                                      datamunge_stats_DecisionTreeRegressor_free);
    cache_training_results();
}

std::size_t DecisionTreeRegressor::node_count() const {
    return datamunge_stats_DecisionTreeRegressor_view(model_.get()).node_count;
}

std::size_t DecisionTreeRegressor::leaf_count() const {
    return datamunge_stats_DecisionTreeRegressor_view(model_.get()).leaf_count;
}

std::size_t DecisionTreeRegressor::depth() const {
    return datamunge_stats_DecisionTreeRegressor_view(model_.get()).depth;
}

std::vector<double> DecisionTreeRegressor::feature_importance() const {
    std::vector<double> importance(predictor_names_.size());
    if (model_) base::check(datamunge_stats_DecisionTreeRegressor_feature_importance(model_.get(), base::view(importance)));
    return importance;
}

double DecisionTreeRegressor::r_squared() const {
    return datamunge_stats_DecisionTreeRegressor_diagnostics(model_.get()).r_squared;
}

double DecisionTreeRegressor::rmse() const {
    return datamunge_stats_DecisionTreeRegressor_diagnostics(model_.get()).rmse;
}

void DecisionTreeRegressor::dump_node(std::ostream& os, std::size_t index, std::size_t indent) const {
    const auto tree = datamunge_stats_DecisionTreeRegressor_view(model_.get());
    const auto& node = tree.nodes[index];
    const auto sse = tree.node_sse.data[index];
    os << std::string(indent * 2, ' ');
    if (node.leaf) {
        os << "* value=" << format_stat(node.value, 3) << "  n=" << node.samples
           << "  sse=" << format_stat(sse, 3) << "\n";
        return;
    }
    os << predictor_names_[node.feature] << " <= " << format_stat(node.threshold, 3) << "?  (n=" << node.samples
       << ", sse=" << format_stat(sse, 3) << ")\n";
    dump_node(os, node.left, indent + 1);
    dump_node(os, node.right, indent + 1);
}

std::string DecisionTreeRegressor::summary() const {
    std::ostringstream out;
    out << "Call:\ntree(formula = " << formula_.text() << ", max_depth = " << options_.max_depth << ")\n\n";

    out << "Tree: " << node_count() << " nodes, " << leaf_count() << " leaves, depth " << depth() << "\n\n";
    if (model_) dump_node(out, 0, 0);

    out << "\nFeature importance:\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nR-squared: " << format_stat(r_squared(), 4) << "\n";
    out << "RMSE: " << format_stat(rmse(), 4) << "  (" << observations_ << " observations)\n";

    return out.str();
}

void DecisionTreeRegressor::print_summary(std::ostream& os) const { os << summary(); }

void DecisionTreeRegressor::print_summary() const { print_summary(std::cout); }

std::vector<double> DecisionTreeRegressor::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "DecisionTreeRegressor::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);

    std::vector<double> result(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    std::vector<double> complete(dm.X.rows());
    base::check(datamunge_stats_DecisionTreeRegressor_predict(model_.get(), matrix_view(dm.X), base::view(complete), {}));
    for (std::size_t i = 0; i < complete.size(); ++i) result[dm.used_row_indices[i]] = complete[i];
    return result;
}

std::vector<std::size_t> DecisionTreeRegressor::apply(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "DecisionTreeRegressor::apply");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    std::vector<std::size_t> result(newdata.nrows(), std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> complete(dm.X.rows());
    base::check(datamunge_stats_DecisionTreeRegressor_predict(model_.get(), matrix_view(dm.X), {},
                                                            datamunge_vec_sz_of(complete.data(), complete.size())));
    for (std::size_t i = 0; i < complete.size(); ++i) result[dm.used_row_indices[i]] = complete[i];
    return result;
}

graphics::RPlot DecisionTreeRegressor::plot_predicted_vs_actual() const {
    return stats::plot_predicted_vs_actual(training_y_, fitted_values_, {.title = "Predicted vs Actual", .x_label = "Actual", .y_label = "Predicted"});
}

graphics::RPlot DecisionTreeRegressor::plot_residuals_vs_fitted() const {
    return stats::plot_residuals_vs_fitted(training_y_, fitted_values_, {.title = "Residuals vs Fitted", .x_label = "Fitted values", .y_label = "Residuals"});
}

std::vector<BinaryTreeNode> DecisionTreeRegressor::tree_nodes() const {
    const auto tree = datamunge_stats_DecisionTreeRegressor_view(model_.get());
    std::vector<BinaryTreeNode> out;
    out.reserve(tree.node_count);
    for (std::size_t i = 0; i < tree.node_count; ++i) {
        const auto& n = tree.nodes[i];
        out.push_back({.leaf = n.leaf != 0, .feature = n.feature, .threshold = n.threshold, .left = n.left,
                       .right = n.right, .depth = n.depth, .samples = n.samples, .value = n.value,
                       .impurity = n.samples ? tree.node_sse.data[i] / static_cast<double>(n.samples) : 0.0,
                       .class_counts = {}});
    }
    return out;
}

graphics::Diagram DecisionTreeRegressor::plot_tree(std::size_t max_nodes) const {
    std::vector<datamunge_text> names;
    names.reserve(predictor_names_.size());
    for (const auto& name : predictor_names_) names.push_back(base::text(name));
    datamunge_plot_Diagram* diagram = nullptr;
    base::check(datamunge_stats_DecisionTreeRegressor_plot_tree(model_.get(), names.data(), names.size(), max_nodes,
                                                             &diagram));
    return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot DecisionTreeRegressor::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout DecisionTreeRegressor::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
