#include <datamunge/stats/gbm_regressor.hpp>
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

namespace {

std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

// Builds a DataFrame with columns "x0".."x{p-1}" from a dense matrix. Used
// to hand the base-learner DecisionTreeRegressor a stable, formula-safe
// column naming scheme regardless of what the real predictor names are
// (categorical dummy names can contain characters the formula parser
// treats specially).
dstruct::DataFrame build_predictor_frame(const linalg::DenseMatrix<double>& X) {
    dstruct::DataFrame frame;
    for (std::size_t j = 0; j < X.cols(); ++j) {
        std::vector<double> column(X.rows());
        for (std::size_t i = 0; i < X.rows(); ++i) column[i] = X(i, j);
        frame.add_column("x" + std::to_string(j), std::move(column));
    }
    return frame;
}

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
    if (options_.n_trees == 0) throw std::invalid_argument("GBMRegressor: n_trees must be at least 1");
    if (options_.subsample <= 0.0 || options_.subsample > 1.0)
        throw std::invalid_argument("GBMRegressor: subsample must be in (0, 1]");

    design_       = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    const auto dm = design_.build_matrix(data, /*require_response=*/true);
    const std::size_t n = dm.X.rows();
    const std::size_t p = dm.X.cols();

    predictor_names_ = design_.coefficient_names;
    observations_     = n;
    training_y_       = dm.y;

    initial_prediction_ = std::accumulate(training_y_.begin(), training_y_.end(), 0.0) / static_cast<double>(n);

    const auto predictor_frame = build_predictor_frame(dm.X);
    const auto tree_formula    = predictor_formula(p);

    DecisionTreeRegressorOptions tree_options;
    tree_options.max_depth         = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf  = options_.min_samples_leaf;

    std::vector<double> scores(n, initial_prediction_);
    const auto           sample_size = static_cast<std::size_t>(std::max(
        1.0, std::round(options_.subsample * static_cast<double>(n))));
    random::SplitMix64 sampler(options_.seed);

    trees_.clear();
    trees_.reserve(options_.n_trees);
    training_deviance_.reserve(options_.n_trees);

    for (std::size_t m = 0; m < options_.n_trees; ++m) {
        std::vector<double> residual(n);
        for (std::size_t i = 0; i < n; ++i) residual[i] = training_y_[i] - scores[i];

        dstruct::DataFrame round_frame;
        std::vector<std::size_t> rows;
        if (options_.subsample < 1.0) {
            std::vector<std::size_t> all(n);
            std::iota(all.begin(), all.end(), 0);
            for (std::size_t i = 0; i < sample_size; ++i) {
                const std::size_t j = i + static_cast<std::size_t>(sampler.next_u64() % (n - i));
                std::swap(all[i], all[j]);
            }
            rows.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(sample_size));
            std::sort(rows.begin(), rows.end());
            round_frame = predictor_frame.take_rows(rows);
            std::vector<double> sub_residual(rows.size());
            for (std::size_t r = 0; r < rows.size(); ++r) sub_residual[r] = residual[rows[r]];
            round_frame.add_column("y", std::move(sub_residual));
        } else {
            round_frame = predictor_frame;
            round_frame.add_column("y", residual);
        }

        trees_.emplace_back(round_frame, tree_formula, tree_options);
        const auto contribution = trees_.back().predict(predictor_frame);
        for (std::size_t i = 0; i < n; ++i) scores[i] += options_.learning_rate * contribution[i];

        double sse = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = training_y_[i] - scores[i];
            sse += d * d;
        }
        training_deviance_.push_back(sse / static_cast<double>(n));
    }

    fitted_ = scores;
}

std::vector<double> GBMRegressor::feature_importance() const {
    const std::size_t   p = predictor_names_.size();
    std::vector<double> importance(p, 0.0);
    for (const auto& tree : trees_) {
        const auto imp = tree.feature_importance();
        for (std::size_t j = 0; j < p; ++j) importance[j] += imp[j];
    }
    if (!trees_.empty())
        for (double& v : importance) v /= static_cast<double>(trees_.size());
    return importance;
}

double GBMRegressor::r_squared() const {
    const double mean =
        std::accumulate(training_y_.begin(), training_y_.end(), 0.0) / static_cast<double>(training_y_.size());
    double tss = 0.0, rss = 0.0;
    for (std::size_t i = 0; i < training_y_.size(); ++i) {
        const double dt = training_y_[i] - mean;
        const double dr = training_y_[i] - fitted_[i];
        tss += dt * dt;
        rss += dr * dr;
    }
    return (tss > 0.0) ? (1.0 - rss / tss) : 1.0;
}

double GBMRegressor::rmse() const {
    double sse = 0.0;
    for (std::size_t i = 0; i < training_y_.size(); ++i) {
        const double d = training_y_[i] - fitted_[i];
        sse += d * d;
    }
    return std::sqrt(sse / static_cast<double>(training_y_.size()));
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
    const auto predictor_frame = build_predictor_frame(dm.X);

    std::vector<double> compact(dm.X.rows(), initial_prediction_);
    for (const auto& tree : trees_) {
        const auto contribution = tree.predict(predictor_frame);
        for (std::size_t i = 0; i < compact.size(); ++i) compact[i] += options_.learning_rate * contribution[i];
    }

    std::vector<double> result(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) result[dm.used_row_indices[i]] = compact[i];
    return result;
}

std::vector<std::vector<double>> GBMRegressor::staged_predict(const dstruct::DataFrame& newdata, const std::vector<std::size_t>& rounds) const {
    for (auto r : rounds)
        if (r > trees_.size()) throw std::invalid_argument("GBMRegressor::staged_predict: round count above n_trees()");
    design_.validate_categorical_levels(newdata, "GBMRegressor::staged_predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    const auto predictor_frame = build_predictor_frame(dm.X);
    std::vector<double> compact(dm.X.rows(), initial_prediction_);
    std::vector<std::vector<double>> out(rounds.size(), std::vector<double>(newdata.nrows(), std::numeric_limits<double>::quiet_NaN()));
    const auto emit = [&](std::size_t done) {
        for (std::size_t s = 0; s < rounds.size(); ++s)
            if (rounds[s] == done)
                for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) out[s][dm.used_row_indices[i]] = compact[i];
    };
    emit(0);
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto& tree = trees_[t];
        const auto contribution = tree.predict(predictor_frame);
        for (std::size_t i = 0; i < compact.size(); ++i) compact[i] += options_.learning_rate * contribution[i];
        emit(t + 1);
    }
    return out;
}

graphics::RPlot GBMRegressor::plot_predicted_vs_actual() const {
    return stats::plot_predicted_vs_actual(training_y_, fitted_, {.title = "Predicted vs Actual", .x_label = "Actual", .y_label = "Predicted"});
}

graphics::RPlot GBMRegressor::plot_residuals_vs_fitted() const {
    return stats::plot_residuals_vs_fitted(training_y_, fitted_, {.title = "Residuals vs Fitted", .x_label = "Fitted values", .y_label = "Residuals"});
}

graphics::RPlot GBMRegressor::plot_training_deviance() const {
    std::vector<double> iteration(training_deviance_.size());
    for (std::size_t i = 0; i < training_deviance_.size(); ++i) iteration[i] = static_cast<double>(i + 1);

    auto plot = graphics::RPlot::create();
    plot.line(iteration, training_deviance_, "training MSE");
    plot.title("Training Deviance").x_label("Boosting iteration").y_label("Mean squared error");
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
