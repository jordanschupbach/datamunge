/// @file gam.cpp
/// @brief Fixed-penalty additive fitting with centered univariate and tensor P-splines.

#include <datamunge/stats/gam.hpp>
#include <datamunge/stats/gam.h>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

#include <cmath>
#include <stdexcept>

namespace datamunge::stats {
/// @brief Private design and prediction helpers.
namespace {

/// @brief Validates the predictor column count and common row length.
/// @param columns Predictor matrix in column order.
/// @param terms Expected number of predictor columns.
/// @return Common row count, which may be zero at prediction time.
/// @throws std::invalid_argument For invalid column counts or ragged columns.
std::size_t row_count(const std::vector<std::vector<double>>& columns, std::size_t terms) {
    if (columns.empty() || columns.size() != terms)
        throw std::invalid_argument("GAM: predictor column count does not match the model");
    const auto n = columns.front().size();
    for (const auto& column : columns)
        if (column.size() != n) throw std::invalid_argument("GAM: predictor columns must be rectangular");
    return n;
}

/// @brief Borrows a list of predictor columns as native vector views.
std::vector<datamunge_cvec_f64> column_views(const std::vector<std::vector<double>>& columns) {
    std::vector<datamunge_cvec_f64> views;
    views.reserve(columns.size());
    for (const auto& column : columns) views.push_back(base::cview(column));
    return views;
}

/// @brief Borrows group label bytes, including embedded nulls, as native text views.
std::vector<datamunge_text> label_views(const std::vector<std::string>& labels) {
    std::vector<datamunge_text> views;
    views.reserve(labels.size());
    for (const auto& label : labels) views.push_back(base::text(label));
    return views;
}

} // namespace

/// @brief Retains fitted bases and their indexed views for every copy of the model.
struct AdditiveModel::Design {
    datamunge_stats_GAMDesign native{}; ///< Native design metadata.
    std::vector<const datamunge_stats_GAMTerm*> terms; ///< Indexed views sharing the native metadata's lifetime.

    /// @brief Releases the native storage when the last fitted model releases it.
    ~Design() { datamunge_stats_GAMDesign_clear(&native); }
};

AdditiveModel::AdditiveModel(const std::vector<double>& y, const std::vector<std::vector<double>>& predictors,
                             const std::vector<std::string>& groups, double group_penalty, const GAMOptions& options)
    : family_(options.family) {
    if (y.empty() || row_count(predictors, predictors.size()) != y.size() || options.max_iter == 0 ||
        !(options.tol > 0) || !std::isfinite(options.tol) ||
        (!options.smooths.empty() && options.smooths.size() != predictors.size()))
        throw std::invalid_argument("GAM: invalid data shape, smooth configuration or solver controls");
    // Validate responses before preparing the predictor design.
    double start;
    base::check(datamunge_stats_gam_initial_intercept(base::cview(y), static_cast<int>(family_), &start));
    const auto labels = label_views(groups);
    datamunge_stats_GAMGroups group_index{};
    const base::Handle<datamunge_stats_GAMGroups, datamunge_stats_GAMGroups_clear> group_owner(&group_index);
    base::check(datamunge_stats_gam_encode_groups(labels.data(), labels.size(), &group_index));
    group_levels_.reserve(group_index.count);
    for (std::size_t j = 0; j < group_index.count; ++j)
        group_levels_.emplace_back(group_index.levels[j].data, group_index.levels[j].size);

    const auto columns = column_views(predictors);
    std::vector<datamunge_stats_GAMSmooth> smooths;
    smooths.reserve(options.smooths.size());
    for (const auto& spec : options.smooths) smooths.push_back({spec.basis_size, spec.lambda});
    std::vector<std::vector<datamunge_stats_GAMTensorMargin>> margins;
    std::vector<datamunge_stats_GAMTensorSmooth> tensors;
    margins.reserve(options.tensor_smooths.size());
    tensors.reserve(options.tensor_smooths.size());
    for (const auto& spec : options.tensor_smooths) {
        auto& axes = margins.emplace_back();
        axes.reserve(spec.margins.size());
        for (const auto& axis : spec.margins) axes.push_back({axis.predictor, axis.basis_size, axis.lambda});
        tensors.push_back({axes.data(), axes.size()});
    }

    auto design = std::make_shared<Design>();
    auto& native = design->native;
    base::check(datamunge_stats_gam_prepare_design(columns.data(), columns.size(),
        smooths.empty() ? nullptr : smooths.data(), tensors.data(), tensors.size(),
        datamunge_cvec_sz_of(group_index.ids, labels.size()), group_index.count, group_penalty, &native));
    const auto p = native.columns;
    datamunge_stats_GAMFit fit{};
    const base::Handle<datamunge_stats_GAMFit, datamunge_stats_GAMFit_clear> owner(&fit);
    base::check(datamunge_stats_gam_fit_design(
        datamunge_cmat_f64_of(native.matrix, native.observations, p),
        datamunge_cmat_f64_of(native.penalty, p, p),
        base::cview(y), static_cast<int>(family_), options.max_iter, options.tol, &fit));
    // Prediction needs the term metadata and coefficients, so release the training matrices.
    datamunge_free(native.matrix);
    native.matrix = nullptr;
    datamunge_free(native.penalty);
    native.penalty = nullptr;
    design->terms.reserve(native.term_count);
    for (std::size_t j = 0; j < native.term_count; ++j) design->terms.push_back(&native.terms[j]);
    design_ = std::move(design);
    coefficients_.assign(fit.coefficients, fit.coefficients + p);
    edf_.assign(fit.edf, fit.edf + p);
    covariance_ = linalg::DenseMatrix<double>(p, p, std::vector<double>(fit.covariance, fit.covariance + p * p));
    response_ = y;
    predictors_ = predictors;
    eta_.assign(fit.eta, fit.eta + fit.observations);
    fitted_.assign(fit.fitted, fit.fitted + fit.observations);
    deviance_ = fit.deviance;
    dispersion_ = fit.dispersion;
    iterations_ = fit.iterations;
    converged_ = fit.converged != 0;
}

std::vector<double> AdditiveModel::smooth_se(std::size_t term, const std::vector<double>& x) const {
    std::vector<double> result(x.size());
    base::check(datamunge_stats_gam_smooth_se(design_ ? &design_->native : nullptr, term,
        datamunge_cmat_f64_of(covariance_.data().data(), covariance_.rows(), covariance_.cols()),
        base::cview(x), datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

double AdditiveModel::effective_degrees_of_freedom() const {
    return datamunge_stats_gam_edf(base::cview(edf_));
}

std::size_t AdditiveModel::term_count() const noexcept {
    return design_ ? design_->native.term_count : 0;
}

std::size_t AdditiveModel::tensor_count() const noexcept {
    return design_ ? design_->native.tensor_count : 0;
}

bool AdditiveModel::term_is_spline(std::size_t term) const {
    const std::vector<const datamunge_stats_GAMTerm*> empty;
    const auto& terms = design_ ? design_->terms : empty;
    return terms.at(term)->knots != nullptr;
}

double AdditiveModel::term_edf(std::size_t term) const {
    if (term >= term_count()) throw std::invalid_argument("GAM: invalid term index");
    const auto& t = design_->native.terms[term];
    return datamunge_stats_gam_edf(datamunge_cvec_f64_of(edf_.data() + t.offset, t.width));
}

double AdditiveModel::tensor_edf(std::size_t tensor) const {
    if (tensor >= tensor_count()) throw std::invalid_argument("GAM: invalid tensor index");
    const auto& t = design_->native.tensors[tensor];
    return datamunge_stats_gam_edf(datamunge_cvec_f64_of(edf_.data() + t.offset, t.width));
}

const std::vector<double>& AdditiveModel::predictor(std::size_t column) const {
    if (column >= predictors_.size()) throw std::invalid_argument("GAM: invalid predictor index");
    return predictors_[column];
}

std::vector<std::size_t> AdditiveModel::tensor_predictors(std::size_t tensor) const {
    if (tensor >= tensor_count()) throw std::invalid_argument("GAM: invalid tensor index");
    const auto& t = design_->native.tensors[tensor];
    return {t.predictors, t.predictors + t.count};
}

std::vector<double> AdditiveModel::working_residuals() const {
    std::vector<double> r(response_.size());
    auto residuals = datamunge_vec_f64_of(r.data(), r.size());
    base::check(datamunge_stats_gam_residuals(static_cast<int>(family_),
        base::cview(response_), base::cview(fitted_), &residuals, nullptr));
    return r;
}

std::vector<double> AdditiveModel::deviance_residuals() const {
    std::vector<double> r(response_.size());
    auto residuals = datamunge_vec_f64_of(r.data(), r.size());
    base::check(datamunge_stats_gam_residuals(static_cast<int>(family_),
        base::cview(response_), base::cview(fitted_), nullptr, &residuals));
    return r;
}

std::vector<double> AdditiveModel::smooth(std::size_t term, const std::vector<double>& x) const {
    std::vector<double> result(x.size());
    base::check(datamunge_stats_gam_smooth(design_ ? &design_->native : nullptr, term, base::cview(coefficients_),
        base::cview(x), datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

std::vector<double> AdditiveModel::tensor_smooth(std::size_t tensor,
    const std::vector<std::vector<double>>& coordinates) const {
    const auto columns = column_views(coordinates);
    std::vector<double> result(coordinates.empty() ? 0 : coordinates.front().size());
    base::check(datamunge_stats_gam_tensor_smooth(design_ ? &design_->native : nullptr, tensor, base::cview(coefficients_),
        columns.data(), columns.size(), datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

std::vector<double> AdditiveModel::predict(const std::vector<std::vector<double>>& predictors,
                                          const std::vector<std::string>& groups) const {
    const auto columns = column_views(predictors);
    const auto labels = label_views(groups);
    const auto levels = groups.empty() ? std::vector<datamunge_text>{} : label_views(group_levels_);
    std::vector<double> result(predictors.empty() ? 0 : predictors.front().size());
    base::check(datamunge_stats_gam_predict(design_ ? &design_->native : nullptr, static_cast<int>(family_), base::cview(coefficients_),
        columns.data(), columns.size(), labels.data(), labels.size(), levels.data(), levels.size(),
        datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

graphics::RPlot AdditiveModel::plot_smooth(std::size_t term, std::size_t points) const {
    auto plot = graphics::RPlot::create();
    {
        graphics::detail::Builder builder(plot);
        base::check(datamunge_stats_gam_plot_smooth(builder.c(), design_ ? &design_->native : nullptr, term, base::cview(coefficients_), points));
    }
    return plot;
}

std::vector<double> AdditiveModel::random_intercepts() const {
    return {coefficients_.end() - group_levels_.size(), coefficients_.end()};
}

AdditiveModel fit_gam(const std::vector<double>& y, const std::vector<std::vector<double>>& predictors,
                      const GAMOptions& options) {
    return AdditiveModel(y, predictors, {}, 0, options);
}

AdditiveModel fit_gamm(const std::vector<double>& y, const std::vector<std::vector<double>>& predictors,
                       const std::vector<std::string>& groups, const GAMMOptions& options) {
    double penalty;
    base::check(datamunge_stats_gam_group_penalty(groups.size(), y.size(), static_cast<int>(options.gam.family),
        options.random_intercept_sd, options.dispersion, &penalty));
    return AdditiveModel(y, predictors, groups, penalty, options.gam);
}

} // namespace datamunge::stats
