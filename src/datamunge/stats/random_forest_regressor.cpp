/// @file random_forest_regressor.cpp
/// @brief Random forest regressor: fitting, out-of-bag error, importance and plots.

#include <datamunge/stats/random_forest_regressor.hpp>
#include <datamunge/base/bridge.hpp>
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

/// @brief Borrows a dense matrix with row-major storage.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Keeps the most recently resolved fitting views valid across the callback.
struct BagDesigns {
    const Formula& formula;                     ///< Original forest formula.
    const dstruct::DataFrame& data;              ///< Complete training rows in input order.
    const std::vector<std::string>& predictors; ///< Global coefficient names in design order.
    std::vector<DesignInfo> layouts;             ///< Bag-specific resolved designs in tree order.
    DesignMatrixData scratch;                   ///< Latest sampled matrix and responses.
};

/// @brief Resolves one bag without changing its sampling order and maps global predictor labels.
datamunge_status bag_design(void* user, std::size_t, datamunge_cvec_sz sample,
    datamunge_cmat_f64* x, datamunge_cvec_f64* y, datamunge_vec_sz feature_map) noexcept {
    return base::guard([&] {
        auto& state = *static_cast<BagDesigns*>(user);
        std::vector<std::size_t> indices(sample.size);
        for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = datamunge_cvec_sz_get(sample, i);
        const auto bag = state.data.take_rows(indices);
        state.layouts.push_back(state.formula.resolve(bag, ResponseKind::Numeric, /*force_no_intercept=*/true));
        const auto& design = state.layouts.back();
        state.scratch = design.build_matrix(bag, /*require_response=*/true);
        *x = matrix_view(state.scratch.X);
        *y = base::cview(state.scratch.y);
        const auto& names = design.coefficient_names;
        for (std::size_t j = 0; j < state.predictors.size(); ++j) {
            const auto local = std::find(names.begin(), names.end(), state.predictors[j]);
            if (local != names.end()) *datamunge_vec_sz_at(feature_map, j) = static_cast<std::size_t>(local - names.begin());
        }
    });
}

/// @brief Checks that the packed native result can be allocated without shape overflow.
std::size_t result_size(std::size_t rows, std::size_t cols) {
    if (cols && rows > std::vector<double>().max_size() / cols)
        throw std::length_error("RandomForestRegressor: prediction output is too large");
    return rows * cols;
}

/// @brief Retains the legacy standard-library order where equivalent values have distinct representations.
std::vector<std::size_t> exceptional_response_order(const std::vector<double>& y) {
    bool negative_zero = false, positive_zero = false;
    const bool has_nan = std::ranges::any_of(y, [&](double value) {
        if (value == 0.0) {
            if (std::signbit(value)) negative_zero = true;
            else positive_zero = true;
        }
        return std::isnan(value);
    });
    if (has_nan || !(negative_zero && positive_zero)) return {};
    std::vector<std::size_t> order(y.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](auto a, auto b) { return y[a] < y[b]; });
    return order;
}

} // namespace

/// @brief Resolves the query using each bag's layout, reusing the matrix for a shared numeric design.
struct RandomForestRegressor::QueryContext {
    const dstruct::DataFrame& data;                   ///< Input rows, including nulls.
    const std::string caller;                         ///< Decision tree method name for categorical errors.
    const DesignInfo* shared = nullptr;               ///< Common numeric layout, when applicable.
    const std::vector<DesignInfo>* during_fit = nullptr; ///< Bag layouts while the native forest is fitting.
    const std::vector<DecisionTreeRegressor>* fitted = nullptr; ///< C++ trees after fitting.
    DesignMatrixData scratch;                         ///< Most recent compact design and row map.

    /// @brief Supplies borrowed compact rows to native prediction.
    static datamunge_status resolve(void* user, std::size_t t, datamunge_cmat_f64* x, datamunge_cvec_sz* rows) noexcept {
        return base::guard([&] {
            auto& state = *static_cast<QueryContext*>(user);
            if (!state.shared || t == 0) {
                const auto& layout = state.shared ? *state.shared :
                    (state.during_fit ? (*state.during_fit)[t] : (*state.fitted)[t].design_);
                layout.validate_categorical_levels(state.data, state.caller);
                state.scratch = layout.build_matrix(state.data, /*require_response=*/false);
            }
            *x = matrix_view(state.scratch.X);
            const auto& used = state.scratch.used_row_indices;
            *rows = used.size() == state.data.nrows() ? datamunge_cvec_sz{} : datamunge_cvec_sz_of(used.data(), used.size());
        });
    }
};

RandomForestRegressor::RandomForestRegressor(const dstruct::DataFrame& data, const std::string& formula,
                                             RandomForestRegressorOptions options)
    : formula_(formula) {
    fit(data, std::move(options));
}

void RandomForestRegressor::fit(const dstruct::DataFrame& data, RandomForestRegressorOptions options) {
    options_ = options;
    const datamunge_stats_RandomForestRegressorOptions opts{options.n_trees, options.max_depth,
        options.min_samples_split, options.min_samples_leaf, options.max_features, options.bootstrap,
        options.sample_fraction, options.seed};
    base::check(datamunge_stats_RandomForestRegressorOptions_check(&opts));

    design_ = formula_.resolve(data, ResponseKind::Numeric, /*force_no_intercept=*/true);
    auto dm = design_.build_matrix(data, /*require_response=*/true);
    predictor_names_ = design_.coefficient_names;
    observations_ = dm.X.rows();
    shared_design_ = design_.categorical_levels.empty() && std::ranges::all_of(design_.columns,
        [](const ResolvedColumn& column) { return column.kind == ResolvedColumnKind::Numeric; });

    datamunge_stats_RandomForestRegressor* ptr = nullptr;
    std::vector<DesignInfo> bag_layouts;
    if (shared_design_) {
        base::check(datamunge_stats_RandomForestRegressor_create(matrix_view(dm.X), base::cview(dm.y), &opts, nullptr, &ptr));
    } else {
        const auto complete = data.take_rows(dm.used_row_indices);
        BagDesigns bag{formula_, complete, predictor_names_, {}, {}};
        bag.layouts.reserve(options_.n_trees);
        QueryContext query{.data = complete, .caller = "DecisionTreeRegressor::predict", .during_fit = &bag.layouts,
                           .scratch = {}};
        const datamunge_stats_RandomForestFitAdapter adapter{bag_design, {QueryContext::resolve, &query}, &bag};
        base::check(datamunge_stats_RandomForestRegressor_create(matrix_view(dm.X), base::cview(dm.y), &opts, &adapter, &ptr));
        bag_layouts = std::move(bag.layouts);
    }
    model_ = std::shared_ptr<const datamunge_stats_RandomForestRegressor>(ptr, datamunge_stats_RandomForestRegressor_free);
    const auto fit = datamunge_stats_RandomForestRegressor_view(model_.get());
    max_features_used_ = fit.max_features;
    fitted_values_.assign(fit.fitted.data, fit.fitted.data + fit.fitted.size);
    oob_rmse_path_.assign(fit.oob_rmse_path.data, fit.oob_rmse_path.data + fit.oob_rmse_path.size);
    oob_r_squared_ = fit.oob_r_squared;
    oob_rmse_ = fit.oob_rmse;
    training_y_ = std::move(dm.y);

    trees_.reserve(fit.tree_count);
    for (std::size_t t = 0; t < fit.tree_count; ++t) {
        const DecisionTreeRegressorOptions controls{.max_depth = opts.max_depth, .min_samples_split = opts.min_samples_split,
            .min_samples_leaf = opts.min_samples_leaf, .max_features = fit.max_features,
            .random_seed = opts.seed * 1000003ULL + t * 7919ULL + 1};
        const auto* tree = datamunge_stats_RandomForestRegressor_tree(model_.get(), t);
        trees_.push_back(DecisionTreeRegressor(formula_, shared_design_ ? design_ : bag_layouts[t], controls,
            std::shared_ptr<const datamunge_stats_DecisionTreeRegressor>(model_, tree)));
    }
}

std::vector<double> RandomForestRegressor::feature_importance() const {
    std::vector<double> out(predictor_names_.size());
    if (model_) base::check(datamunge_stats_RandomForestRegressor_feature_importance(model_.get(), base::view(out)));
    return out;
}

double RandomForestRegressor::r_squared() const {
    return datamunge_stats_RandomForestRegressor_diagnostics(model_.get()).r_squared;
}

double RandomForestRegressor::rmse() const {
    return datamunge_stats_RandomForestRegressor_diagnostics(model_.get()).rmse;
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
    std::vector<double> out(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    if (!model_) return out;
    QueryContext query{.data = newdata, .caller = "DecisionTreeRegressor::predict",
                       .shared = shared_design_ ? &design_ : nullptr, .fitted = &trees_, .scratch = {}};
    const datamunge_stats_RandomForestQueryAdapter adapter{QueryContext::resolve, &query};
    base::check(datamunge_stats_RandomForestRegressor_predict(model_.get(),
        datamunge_cmat_f64_of(nullptr, newdata.nrows(), predictor_names_.size()), &adapter, base::view(out), {}));
    return out;
}

std::vector<std::vector<double>> RandomForestRegressor::tree_predictions(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "RandomForestRegressor::tree_predictions");
    const std::size_t rows = newdata.nrows(), cols = trees_.size();
    std::vector<std::vector<double>> out(rows);
    if (!model_) return out;
    std::vector<double> values(result_size(rows, cols));
    QueryContext query{.data = newdata, .caller = "DecisionTreeRegressor::predict",
                       .shared = shared_design_ ? &design_ : nullptr, .fitted = &trees_, .scratch = {}};
    const datamunge_stats_RandomForestQueryAdapter adapter{QueryContext::resolve, &query};
    base::check(datamunge_stats_RandomForestRegressor_predict(model_.get(),
        datamunge_cmat_f64_of(nullptr, rows, predictor_names_.size()), &adapter, {},
        datamunge_mat_f64_of(values.data(), rows, cols)));
    for (std::size_t row = 0; row < rows; ++row)
        out[row].assign(values.data() + row * cols, values.data() + (row + 1) * cols);
    return out;
}

std::vector<std::vector<double>> RandomForestRegressor::predict_quantiles(const dstruct::DataFrame& newdata,
                                                                          const std::vector<double>& probabilities) const {
    for (double p : probabilities)
        if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("RandomForestRegressor::predict_quantiles: probabilities must lie in [0, 1]");
    design_.validate_categorical_levels(newdata, "RandomForestRegressor::predict_quantiles");
    const std::size_t rows = newdata.nrows(), cols = probabilities.size();
    if (!model_) return std::vector<std::vector<double>>(rows,
        std::vector<double>(cols, std::numeric_limits<double>::quiet_NaN()));
    std::vector<double> values(result_size(rows, cols));
    QueryContext query{.data = newdata, .caller = "DecisionTreeRegressor::apply",
                       .shared = shared_design_ ? &design_ : nullptr, .fitted = &trees_, .scratch = {}};
    const datamunge_stats_RandomForestQueryAdapter adapter{QueryContext::resolve, &query};
    const auto order = exceptional_response_order(training_y_);
    base::check(datamunge_stats_RandomForestRegressor_predict_quantiles(model_.get(),
        datamunge_cmat_f64_of(nullptr, rows, predictor_names_.size()), &adapter, base::cview(probabilities),
        datamunge_cvec_sz_of(order.data(), order.size()),
        datamunge_mat_f64_of(values.data(), rows, cols)));
    std::vector<std::vector<double>> out(rows);
    if (cols)
        for (std::size_t row = 0; row < rows; ++row)
            out[row].assign(values.data() + row * cols, values.data() + (row + 1) * cols);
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
