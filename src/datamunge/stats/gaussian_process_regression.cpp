/// @file gaussian_process_regression.cpp
/// @brief Formula, DataFrame and plot adapters for the native Gaussian-process fit.

#include <datamunge/stats/gaussian_process_regression.hpp>
#include <datamunge/stats/gaussian_process_regression.h>

#include <datamunge/plot/diagnostic_panels.hpp>

#include "../plot/detail/builder.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Borrowed views and table conversions for the Gaussian-process adapter.
namespace {

using base::cview;
using base::text;
using base::view;
using graphics::detail::Builder;

/// @brief Quiet NaN used for omitted rows in user-facing output.
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

/// @brief Formats textual model summaries with the same C++ stream locale.
std::string format_stat(double value, int precision = 4) {
    if (std::isnan(value)) return "NaN";
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

/// @brief Borrows a packed row-major design.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& a) {
    return datamunge_cmat_f64_of(a.data().data(), a.rows(), a.cols());
}

/// @brief Copies a packed native result into a C++ vector-owning API field.
std::vector<double> copy_column(datamunge_cvec_f64 a) { return {a.data, a.data + a.size}; }

/// @brief Borrows writable storage for all pointwise results.
datamunge_stats_GaussianProcessRegressionPrediction prediction_view(GaussianProcessRegressionPrediction& p) {
    return {view(p.fit), view(p.se_fit), view(p.lower), view(p.upper)};
}

/// @brief Creates four arrays with a value for each original query-frame row.
GaussianProcessRegressionPrediction prediction_storage(std::size_t n) {
    return {std::vector<double>(n, missing), std::vector<double>(n, missing), std::vector<double>(n, missing),
            std::vector<double>(n, missing)};
}

/// @brief Converts borrowed candidate records into the historical search table.
dstruct::DataFrame search_table(const datamunge_stats_GaussianProcessRegressionView& fit) {
    std::vector<double> length, noise, variance, ll, original, selected;
    for (std::size_t i = 0; i < fit.search_count; ++i) {
        const auto& row = fit.search[i];
        length.push_back(row.length_scale);
        noise.push_back(row.noise_ratio);
        variance.push_back(row.signal_variance);
        ll.push_back(row.log_likelihood);
        original.push_back(row.log_likelihood_original);
        selected.push_back(row.selected ? 1 : 0);
    }
    dstruct::DataFrame table;
    table.add_column("length_scale", std::move(length));
    table.add_column("noise_ratio", std::move(noise));
    table.add_column("signal_variance", std::move(variance));
    table.add_column("log_likelihood", std::move(ll));
    table.add_column("log_likelihood_original", std::move(original));
    table.add_column("selected", std::move(selected));
    return table;
}

} // namespace

GaussianProcessRegression::GaussianProcessRegression(const dstruct::DataFrame& data, const std::string& formula,
    GaussianProcessRegressionOptions options) : formula_(formula), options_(options) { fit(data); }

void GaussianProcessRegression::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_GaussianProcessRegressionOptions options{options_.length_scale, options_.noise_ratio,
        options_.n_length_scale_grid, options_.n_noise_grid, options_.standardize, options_.jitter_ratio};
    base::check(datamunge_stats_GaussianProcessRegressionOptions_check(&options));
    design_ = formula_.resolve(data, ResponseKind::Numeric, true);
    const auto dm = design_.build_matrix(data, true);
    datamunge_stats_GaussianProcessRegression* core = nullptr;
    base::check(datamunge_stats_GaussianProcessRegression_create(matrix_view(dm.X), cview(dm.y), &options, &core));
    model_ = std::shared_ptr<const datamunge_stats_GaussianProcessRegression>(
        core, datamunge_stats_GaussianProcessRegression_free);
    const auto result = datamunge_stats_GaussianProcessRegression_view(core);
    predictor_names_ = design_.coefficient_names;
    kept_rows_ = dm.used_row_indices;
    observations_ = result.observations;
    y_mean_ = result.response_mean;
    y_scale_ = result.response_scale;
    length_scale_used_ = result.length_scale;
    noise_ratio_used_ = result.noise_ratio;
    signal_variance_used_ = result.signal_variance;
    log_marginal_likelihood_used_ = result.log_likelihood;
    feature_scale_ = copy_column(result.feature_scale);
    length_scale_grid_ = copy_column(result.length_grid);
    length_scale_profile_ll_ = copy_column(result.length_profile);
    training_y_ = copy_column(result.observed);
    fitted_ = copy_column(result.fitted);
    posterior_fitted_ = copy_column(result.posterior);
    loo_sd_ = copy_column(result.loo_sd);
    search_ = search_table(result);
}

double GaussianProcessRegression::log_marginal_likelihood_original() const {
    return datamunge_stats_GaussianProcessRegression_log_marginal_likelihood_original(model_.get());
}

double GaussianProcessRegression::r_squared() const {
    return datamunge_stats_GaussianProcessRegression_summary(model_.get()).r_squared;
}

double GaussianProcessRegression::rmse() const {
    return datamunge_stats_GaussianProcessRegression_summary(model_.get()).rmse;
}

std::string GaussianProcessRegression::summary() const {
    const auto metrics = datamunge_stats_GaussianProcessRegression_summary(model_.get());
    std::ostringstream out;
    out << "Call:\ngp(formula = " << formula_.text() << ", kernel = \"rbf\")\n\n";
    out << "Length scale: " << format_stat(length_scale_used_) << (length_scale_was_selected() ? " (grid-selected)" : " (fixed)") << "\n";
    out << "Signal variance: " << format_stat(signal_variance_used_) << " (profiled; standardized response units)\n";
    out << "Noise variance: " << format_stat(metrics.noise_variance) << " (standardized response units; "
        << (noise_ratio_was_selected() ? "grid-selected" : "fixed") << "; excludes jitter)\n";
    out << "Jitter ratio: " << options_.jitter_ratio << "\n";
    out << "Log marginal likelihood: " << format_stat(log_marginal_likelihood_used_) << " (standardized response)\n";
    out << "Log marginal likelihood, original response: " << format_stat(metrics.log_likelihood_original) << "\n";
    out << "\nConditional leave-one-out R-squared: " << format_stat(metrics.r_squared) << "\n";
    out << "Conditional leave-one-out RMSE: " << format_stat(metrics.rmse) << " (" << observations_ << " observations)\n";
    out << "Deletion diagnostics hold full-data preprocessing and hyperparameters fixed.\n";
    return out.str();
}

void GaussianProcessRegression::print_summary(std::ostream& os) const { os << summary(); }
void GaussianProcessRegression::print_summary() const { print_summary(std::cout); }

std::vector<double> GaussianProcessRegression::predict(const dstruct::DataFrame& newdata) const {
    return predict_detail(newdata).fit;
}

GaussianProcessRegressionPrediction GaussianProcessRegression::predict_detail(const dstruct::DataFrame& newdata,
    double level) const {
    return predict_impl(newdata, level, false);
}

GaussianProcessRegressionPrediction GaussianProcessRegression::predict_observation_detail(const dstruct::DataFrame& newdata,
    double level) const {
    return predict_impl(newdata, level, true);
}

GaussianProcessRegressionPrediction GaussianProcessRegression::predict_impl(const dstruct::DataFrame& newdata,
    double level, bool observation_noise) const {
    double quantile;
    base::check(datamunge_stats_GaussianProcessRegression_interval_quantile(level, &quantile));
    if (!newdata.nrows()) return {};
    design_.validate_categorical_levels(newdata, "GaussianProcessRegression::predict");
    const auto dm = design_.build_matrix(newdata, false);
    auto result = prediction_storage(newdata.nrows());
    if (dm.X.rows() == newdata.nrows()) {
        base::check(datamunge_stats_GaussianProcessRegression_predict(
            model_.get(), matrix_view(dm.X), level, observation_noise, prediction_view(result)));
        return result;
    }
    auto compact = prediction_storage(dm.X.rows());
    base::check(datamunge_stats_GaussianProcessRegression_predict(
        model_.get(), matrix_view(dm.X), level, observation_noise, prediction_view(compact)));
    for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) {
        const auto row = dm.used_row_indices[i];
        result.fit[row] = compact.fit[i];
        result.se_fit[row] = compact.se_fit[i];
        result.lower[row] = compact.lower[i];
        result.upper[row] = compact.upper[i];
    }
    return result;
}

linalg::DenseMatrix<double> GaussianProcessRegression::predict_covariance(const dstruct::DataFrame& newdata,
    bool observation_noise) const {
    return covariance_impl(newdata, false, observation_noise);
}

linalg::DenseMatrix<double> GaussianProcessRegression::prior_covariance(const dstruct::DataFrame& newdata) const {
    return covariance_impl(newdata, true, false);
}

linalg::DenseMatrix<double> GaussianProcessRegression::covariance_impl(const dstruct::DataFrame& newdata,
    bool prior, bool observation_noise) const {
    const std::size_t n = newdata.nrows();
    linalg::DenseMatrix<double> result(n, n, missing);
    if (!n) return result;
    design_.validate_categorical_levels(newdata, prior ? "GaussianProcessRegression::prior_covariance" :
        "GaussianProcessRegression::predict_covariance");
    const auto dm = design_.build_matrix(newdata, false);
    const std::size_t used = dm.X.rows();
    if (used == n) {
        base::check(datamunge_stats_GaussianProcessRegression_covariance(model_.get(), matrix_view(dm.X),
            prior, observation_noise, datamunge_mat_f64_of(result.data().data(), n, n)));
        return result;
    }
    linalg::DenseMatrix<double> compact(used, used, 0);
    base::check(datamunge_stats_GaussianProcessRegression_covariance(model_.get(), matrix_view(dm.X),
        prior, observation_noise, datamunge_mat_f64_of(compact.data().data(), used, used)));
    for (std::size_t i = 0; i < used; ++i)
        for (std::size_t j = 0; j < used; ++j)
            result(dm.used_row_indices[i], dm.used_row_indices[j]) = compact(i, j);
    return result;
}

dstruct::DataFrame GaussianProcessRegression::prediction_table(const dstruct::DataFrame& newdata, double level) const {
    auto latent = predict_detail(newdata, level);
    const std::size_t n = newdata.nrows();
    std::vector<double> row(n), sd(n), lo(n), hi(n);
    base::check(datamunge_stats_GaussianProcessRegression_observation_intervals(model_.get(), level,
        cview(latent.fit), cview(latent.se_fit), view(sd), view(lo), view(hi)));
    for (std::size_t i = 0; i < n; ++i) row[i] = static_cast<double>(i + 1);
    dstruct::DataFrame table;
    table.add_column("row", std::move(row));
    table.add_column("mean", std::move(latent.fit));
    table.add_column("latent_sd", std::move(latent.se_fit));
    table.add_column("observation_sd", std::move(sd));
    table.add_column("latent_lower", std::move(latent.lower));
    table.add_column("latent_upper", std::move(latent.upper));
    table.add_column("observation_lower", std::move(lo));
    table.add_column("observation_upper", std::move(hi));
    return table;
}

dstruct::DataFrame GaussianProcessRegression::training_details() const {
    std::vector<double> row(observations_), residual(observations_), z(observations_);
    for (std::size_t i = 0; i < observations_; ++i) row[i] = static_cast<double>(kept_rows_[i] + 1);
    base::check(datamunge_stats_GaussianProcessRegression_residuals(model_.get(), view(residual), view(z)));
    dstruct::DataFrame table;
    table.add_column("row", std::move(row));
    table.add_column("observed", training_y_);
    table.add_column("posterior_mean", posterior_fitted_);
    table.add_column("loo_mean", fitted_);
    table.add_column("loo_residual", std::move(residual));
    table.add_column("loo_observation_sd", loo_sd_);
    table.add_column("loo_z", std::move(z));
    return table;
}

dstruct::DataFrame GaussianProcessRegression::model_summary() const {
    const auto summary = datamunge_stats_GaussianProcessRegression_summary(model_.get());
    dstruct::DataFrame table;
    table.add_column("n", std::vector<double>{static_cast<double>(observations_)});
    table.add_column("length_scale", std::vector<double>{length_scale()});
    table.add_column("noise_ratio", std::vector<double>{noise_ratio()});
    table.add_column("jitter_ratio", std::vector<double>{jitter_ratio()});
    table.add_column("signal_variance_y", std::vector<double>{summary.signal_variance_y});
    table.add_column("noise_variance_y", std::vector<double>{summary.noise_variance_y});
    table.add_column("log_likelihood_y", std::vector<double>{summary.log_likelihood_original});
    table.add_column("conditional_loo_rmse", std::vector<double>{summary.rmse});
    table.add_column("conditional_loo_r_squared", std::vector<double>{summary.r_squared});
    table.add_column("posterior_rmse", std::vector<double>{summary.posterior_rmse});
    return table;
}

dstruct::DataFrame GaussianProcessRegression::score(const dstruct::DataFrame& data, double level) const {
    if (!data.has_column(design_.response_name))
        throw std::invalid_argument("GaussianProcessRegression::score: response column missing");
    const auto predicted = prediction_table(data, level);
    const auto column = [&](const char* name) { return cview(predicted.numeric_column(name).values()); };
    std::vector<double> actual(data.nrows());
    std::vector<std::uint8_t> present(data.nrows());
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        if (const auto value = data.optional_double_at(design_.response_name, i)) {
            if (!std::isfinite(*value))
                throw std::invalid_argument("GaussianProcessRegression::score: response must be finite");
            actual[i] = *value;
            present[i] = 1;
        }
    }
    datamunge_stats_GaussianProcessScore scores{};
    base::check(datamunge_stats_GaussianProcessRegression_score(cview(actual), cview(present), column("mean"),
        column("observation_sd"), column("latent_lower"), column("latent_upper"), column("observation_lower"),
        column("observation_upper"), &scores));
    dstruct::DataFrame table;
    table.add_column("n", std::vector<double>{static_cast<double>(scores.n)});
    table.add_column("rmse", std::vector<double>{scores.rmse});
    table.add_column("mae", std::vector<double>{scores.mae});
    table.add_column("r_squared", std::vector<double>{scores.r_squared});
    table.add_column("latent_coverage", std::vector<double>{scores.latent_coverage});
    table.add_column("observation_coverage", std::vector<double>{scores.observation_coverage});
    table.add_column("mean_observation_width", std::vector<double>{scores.mean_observation_width});
    table.add_column("mean_nlpd", std::vector<double>{scores.mean_nlpd});
    return table;
}

graphics::RPlot GaussianProcessRegression::plot_fit(const dstruct::DataFrame& data, std::size_t grid_resolution,
    double level) const {
    if (predictor_names_.size() != 1 || !data.has_column(predictor_names_[0]))
        throw std::invalid_argument("GaussianProcessRegression::plot_fit: requires one raw named numeric predictor");
    const auto& name = predictor_names_[0];
    std::vector<double> grid_x(grid_resolution);
    base::check(datamunge_stats_GaussianProcessRegression_fit_grid(model_.get(), view(grid_x)));
    dstruct::DataFrame grid;
    grid.add_column(name, grid_x);
    const auto detail = predict_detail(grid, level);
    std::vector<double> x, y;
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        const auto a = data.optional_double_at(name, i), b = data.optional_double_at(design_.response_name, i);
        if (!a || !b) continue;
        if (!std::isfinite(*a) || !std::isfinite(*b))
            throw std::invalid_argument("GaussianProcessRegression::plot_fit: overlay values must be finite");
        x.push_back(*a);
        y.push_back(*b);
    }
    auto plot = graphics::RPlot::create();
    Builder builder(plot);
    base::check(datamunge_stats_GaussianProcessRegression_plot_fit(builder.c(), x.data(), y.data(), x.size(),
        grid_x.data(), detail.fit.data(), detail.lower.data(), detail.upper.data(), grid_x.size(), text(name),
        text(design_.response_name)));
    return plot;
}

graphics::RPlot GaussianProcessRegression::plot_predicted_vs_actual() const {
    auto plot = graphics::RPlot::create();
    Builder builder(plot);
    base::check(datamunge_stats_GaussianProcessRegression_plot_predicted_vs_actual(model_.get(), builder.c()));
    return plot;
}

graphics::RPlot GaussianProcessRegression::plot_residuals_vs_fitted() const {
    auto plot = graphics::RPlot::create();
    Builder builder(plot);
    base::check(datamunge_stats_GaussianProcessRegression_plot_residuals_vs_fitted(model_.get(), builder.c()));
    return plot;
}

graphics::RPlot GaussianProcessRegression::plot_length_scale_profile() const {
    auto plot = graphics::RPlot::create();
    Builder builder(plot);
    base::check(datamunge_stats_GaussianProcessRegression_plot_length_scale_profile(model_.get(), builder.c()));
    return plot;
}

graphics::RLayout GaussianProcessRegression::plot_diagnostics() const {
    std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual()};
    graphics::optional_panel(panels, [&] { return plot_length_scale_profile(); });
    return graphics::diagnostic_panels(panels);
}

} // namespace datamunge::stats
