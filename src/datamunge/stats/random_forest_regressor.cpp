/// @file random_forest_regressor.cpp
/// @brief Random forest regressor: fitting, out-of-bag error, importance and plots.

#include <datamunge/stats/random_forest_regressor.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/stats/regression_plots.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Formatting helpers for the regressor summary.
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

} // namespace

RandomForestRegressor::RandomForestRegressor(const dstruct::DataFrame& data, const std::string& formula,
                                             RandomForestRegressorOptions options)
    : formula_(formula) {
    fit(data, std::move(options));
}

void RandomForestRegressor::fit(const dstruct::DataFrame& data, RandomForestRegressorOptions options) {
    options_ = options;
    if (options_.n_trees == 0) throw std::invalid_argument("RandomForestRegressor: n_trees must be at least 1");
    if (options_.sample_fraction <= 0.0)
        throw std::invalid_argument("RandomForestRegressor: sample_fraction must be positive");

    design_ = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    auto              dm = design_.build_matrix(data, /*require_response=*/true);
    const std::size_t n  = dm.X.rows();
    const std::size_t p  = dm.X.cols();

    predictor_names_ = design_.coefficient_names;
    observations_    = n;
    training_y_      = dm.y;
    // Rows with a missing value are dropped; every row index below refers to this frame.
    const auto complete = data.take_rows(dm.used_row_indices);

    max_features_used_ = options_.max_features;
    if (max_features_used_ == 0)
        max_features_used_ = std::max<std::size_t>(1, static_cast<std::size_t>(static_cast<double>(p) / 3.0));
    max_features_used_ = std::min(max_features_used_, p);

    const auto sample_size = static_cast<std::size_t>(
        std::max(1.0, std::round(options_.sample_fraction * static_cast<double>(n))));

    random::SplitMix64 sampler(options_.seed);

    trees_.clear();
    trees_.reserve(options_.n_trees);
    in_bag_.assign(options_.n_trees, std::vector<bool>(n, false));

    DecisionTreeRegressorOptions tree_options;
    tree_options.max_depth         = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf  = options_.min_samples_leaf;
    tree_options.max_features      = max_features_used_;

    for (std::size_t t = 0; t < options_.n_trees; ++t) {
        std::vector<std::size_t> indices;
        indices.reserve(sample_size);
        std::vector<bool> in_bag(n, false);

        if (options_.bootstrap) {
            for (std::size_t i = 0; i < sample_size; ++i) {
                const auto idx = static_cast<std::size_t>(sampler.next_u64() % n);
                indices.push_back(idx);
                in_bag[idx] = true;
            }
        } else {
            std::vector<std::size_t> all(n);
            std::iota(all.begin(), all.end(), 0);
            const auto take = std::min(sample_size, n);
            for (std::size_t i = 0; i < take; ++i) {
                const std::size_t j = i + static_cast<std::size_t>(sampler.next_u64() % (n - i));
                std::swap(all[i], all[j]);
                indices.push_back(all[i]);
                in_bag[all[i]] = true;
            }
        }

        const auto bootstrap_frame = complete.take_rows(indices);
        tree_options.random_seed   = options_.seed * 1000003ULL + t * 7919ULL + 1;

        trees_.emplace_back(bootstrap_frame, formula_.text(), tree_options);
        in_bag_[t] = std::move(in_bag);
    }

    fitted_values_ = predict(complete);
    training_leaves_.clear();
    training_leaves_.reserve(trees_.size());
    for (const auto& tree : trees_) training_leaves_.push_back(tree.apply(complete));

    std::vector<double>      oob_sum(n, 0.0);
    std::vector<std::size_t> oob_count(n, 0);
    oob_rmse_path_.assign(trees_.size(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto preds = trees_[t].predict(complete);
        for (std::size_t i = 0; i < n; ++i) {
            if (in_bag_[t][i] || std::isnan(preds[i])) continue;
            oob_sum[i] += preds[i];
            ++oob_count[i];
        }
        double path_sse = 0.0;
        std::size_t path_rows = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (oob_count[i] == 0) continue;
            const double r = training_y_[i] - oob_sum[i] / static_cast<double>(oob_count[i]);
            path_sse += r * r;
            ++path_rows;
        }
        if (path_rows > 0) oob_rmse_path_[t] = std::sqrt(path_sse / static_cast<double>(path_rows));
    }
    double sse = 0.0, tss = 0.0;
    std::size_t considered = 0;
    const double mean_y =
        std::accumulate(training_y_.begin(), training_y_.end(), 0.0) / static_cast<double>(training_y_.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (oob_count[i] == 0) continue;
        const double pred = oob_sum[i] / static_cast<double>(oob_count[i]);
        const double dr   = training_y_[i] - pred;
        const double dt   = training_y_[i] - mean_y;
        sse += dr * dr;
        tss += dt * dt;
        ++considered;
    }
    oob_rmse_      = considered > 0 ? std::sqrt(sse / static_cast<double>(considered))
                                     : std::numeric_limits<double>::quiet_NaN();
    oob_r_squared_ = (considered > 0 && tss > 0.0) ? (1.0 - sse / tss) : std::numeric_limits<double>::quiet_NaN();
}

std::vector<double> RandomForestRegressor::feature_importance() const {
    std::vector<double>      importance(predictor_names_.size(), 0.0);
    std::vector<std::size_t> counts(predictor_names_.size(), 0);
    for (const auto& tree : trees_) {
        const auto& tree_predictors = tree.predictor_names();
        const auto  tree_importance = tree.feature_importance();
        for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
            const auto it = std::find(tree_predictors.begin(), tree_predictors.end(), predictor_names_[j]);
            if (it == tree_predictors.end()) continue;
            importance[j] += tree_importance[static_cast<std::size_t>(it - tree_predictors.begin())];
            ++counts[j];
        }
    }
    for (std::size_t j = 0; j < importance.size(); ++j)
        if (counts[j] > 0) importance[j] /= static_cast<double>(counts[j]);
    const double sum = std::accumulate(importance.begin(), importance.end(), 0.0);
    if (sum > 0.0)
        for (double& v : importance) v /= sum;
    return importance;
}

double RandomForestRegressor::r_squared() const {
    const double mean =
        std::accumulate(training_y_.begin(), training_y_.end(), 0.0) / static_cast<double>(training_y_.size());
    double tss = 0.0, rss = 0.0;
    for (std::size_t i = 0; i < training_y_.size(); ++i) {
        const double dt = training_y_[i] - mean;
        const double dr = training_y_[i] - fitted_values_[i];
        tss += dt * dt;
        rss += dr * dr;
    }
    return (tss > 0.0) ? (1.0 - rss / tss) : 1.0;
}

double RandomForestRegressor::rmse() const {
    double sse = 0.0;
    for (std::size_t i = 0; i < training_y_.size(); ++i) {
        const double d = training_y_[i] - fitted_values_[i];
        sse += d * d;
    }
    return std::sqrt(sse / static_cast<double>(training_y_.size()));
}

std::string RandomForestRegressor::summary() const {
    std::ostringstream out;
    out << "Call:\nrandomForest(formula = " << formula_.text() << ", n_trees = " << options_.n_trees
        << ", max_features = " << max_features_used_ << ", max_depth = " << options_.max_depth << ")\n\n";

    out << "Trees: " << trees_.size() << "  (max_features per split: " << max_features_used_ << " of "
        << predictor_names_.size() << ")\n\n";

    out << "Feature importance:\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nR-squared: " << format_stat(r_squared(), 4) << "\n";
    out << "RMSE: " << format_stat(rmse(), 4) << "  (" << observations_ << " observations)\n";
    out << "Out-of-bag R-squared: " << format_stat(oob_r_squared_, 4) << "\n";
    out << "Out-of-bag RMSE: " << format_stat(oob_rmse_, 4) << "\n";

    return out.str();
}

void RandomForestRegressor::print_summary(std::ostream& os) const { os << summary(); }

void RandomForestRegressor::print_summary() const { print_summary(std::cout); }

std::vector<double> RandomForestRegressor::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "RandomForestRegressor::predict");
    const std::size_t n = newdata.nrows();

    std::vector<double>      sum(n, 0.0);
    std::vector<std::size_t> count(n, 0);
    for (const auto& tree : trees_) {
        const auto preds = tree.predict(newdata);
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isnan(preds[i])) continue;
            sum[i] += preds[i];
            ++count[i];
        }
    }

    std::vector<double> result(n, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < n; ++i)
        if (count[i] > 0) result[i] = sum[i] / static_cast<double>(count[i]);
    return result;
}

std::vector<std::vector<double>> RandomForestRegressor::tree_predictions(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "RandomForestRegressor::tree_predictions");
    const std::size_t n = newdata.nrows();
    std::vector<std::vector<double>> out(n, std::vector<double>(trees_.size(), std::numeric_limits<double>::quiet_NaN()));
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto preds = trees_[t].predict(newdata);
        for (std::size_t i = 0; i < n; ++i) out[i][t] = preds[i];
    }
    return out;
}

std::vector<std::vector<double>> RandomForestRegressor::predict_quantiles(const dstruct::DataFrame& newdata,
                                                                          const std::vector<double>& probabilities) const {
    for (double p : probabilities)
        if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("RandomForestRegressor::predict_quantiles: probabilities must lie in [0, 1]");
    design_.validate_categorical_levels(newdata, "RandomForestRegressor::predict_quantiles");
    const std::size_t n = newdata.nrows(), m = training_y_.size(), T = trees_.size();
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    // Leaf sizes per tree, counting all training rows.
    std::vector<std::vector<std::size_t>> leaf_size(T);
    for (std::size_t t = 0; t < T; ++t) {
        leaf_size[t].assign(trees_[t].node_count(), 0);
        for (std::size_t i = 0; i < m; ++i) ++leaf_size[t][training_leaves_[t][i]];
    }
    std::vector<std::vector<std::size_t>> query(T);
    for (std::size_t t = 0; t < T; ++t) query[t] = trees_[t].apply(newdata);
    std::vector<std::size_t> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](auto a, auto b) { return training_y_[a] < training_y_[b]; });
    std::vector<std::vector<double>> out(n, std::vector<double>(probabilities.size(), std::numeric_limits<double>::quiet_NaN()));
    std::vector<double> w(m);
    for (std::size_t r = 0; r < n; ++r) {
        std::ranges::fill(w, 0.0);
        std::size_t used = 0;
        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t leaf = query[t][r];
            if (leaf == none || leaf_size[t][leaf] == 0) continue;
            ++used;
            const double share = 1.0 / static_cast<double>(leaf_size[t][leaf]);
            for (std::size_t i = 0; i < m; ++i)
                if (training_leaves_[t][i] == leaf) w[i] += share;
        }
        if (used == 0) continue;
        for (double& v : w) v /= static_cast<double>(used);
        for (std::size_t k = 0; k < probabilities.size(); ++k) {
            double cum = 0.0;
            double value = training_y_[order.back()];
            for (std::size_t i : order) {
                cum += w[i];
                if (cum >= probabilities[k] - 1e-12 && w[i] > 0) {
                    value = training_y_[i];
                    break;
                }
            }
            out[r][k] = value;
        }
    }
    return out;
}

graphics::RPlot RandomForestRegressor::plot_predicted_vs_actual() const {
    return stats::plot_predicted_vs_actual(training_y_, fitted_values_, {.title = "Predicted vs Actual", .x_label = "Actual", .y_label = "Predicted"});
}

graphics::RPlot RandomForestRegressor::plot_residuals_vs_fitted() const {
    return stats::plot_residuals_vs_fitted(training_y_, fitted_values_, {.title = "Residuals vs Fitted", .x_label = "Fitted values", .y_label = "Residuals"});
}


graphics::RPlot RandomForestRegressor::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout RandomForestRegressor::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual(), plot_feature_importance()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
