/// @file lm.cpp
/// @brief C++ API of stats::LM over the C implementation (datamunge/stats/lm.h): formula and
///        DataFrame model frames, term labels, tables and the diagnostic layout stay here.

#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/lm.h>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/regression.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief Scatters per-fitted-row values back to all @p total_rows rows, NaN for dropped rows.
/// @param used_rows  Data row of each compact entry.
/// @param total_rows  Rows in the data frame.
/// @param compact  One value per used row.
/// @return @p total_rows values.
std::vector<double> expand_to_full(const std::vector<std::size_t>& used_rows, std::size_t total_rows,
                                   const std::vector<double>& compact) {
    std::vector<double> out(total_rows, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < used_rows.size(); ++i) out[used_rows[i]] = compact[i];
    return out;
}

/// @brief Owns a C fit.
struct FitOwner {
    datamunge_stats_LmFit f{}; ///< The fit.
    ~FitOwner() { datamunge_stats_LmFit_free(&f); }
};

/// @brief C design view of a dense matrix or a CSR matrix.
/// @param dense Dense design (used when @p sparse is null).
/// @param sparse Sparse design or null.
/// @return The borrowed view.
datamunge_stats_LmDesign design_view(const linalg::DenseMatrix<double>& dense,
                                     const std::optional<linalg::SparseCSR<double>>& sparse) {
    datamunge_stats_LmDesign d{};
    if (sparse) {
        d.rows    = sparse->nrows;
        d.cols    = sparse->ncols;
        d.row_ptr = sparse->row_ptr.data();
        d.col_idx = sparse->col_idx.data();
        d.values  = sparse->values.data();
    } else {
        d.rows  = dense.rows();
        d.cols  = dense.cols();
        d.dense = dense.data().data();
    }
    return d;
}

/// @brief C solver options.
datamunge_linalg_SolverOptions solver_of(const linalg::SparseLinearRegressionOptions& o) {
    return {o.solver.tol, o.solver.max_iter};
}

/// @brief Copies a C row-major p x p matrix.
linalg::DenseMatrix<double> matrix_of(const double* data, std::size_t p) {
    linalg::DenseMatrix<double> m(p, p);
    for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) m(i, j) = data[i * p + j];
    return m;
}

/// @brief Borrowed C view of a fitted model's public results (covariances left out).
/// @param m The model.
/// @return The view (valid while @p m lives).
datamunge_stats_LmFit fit_view(const LM& m) {
    datamunge_stats_LmFit f{};
    const auto ptr = [](const std::vector<double>& v) { return const_cast<double*>(v.data()); };
    f.observations           = m.observations();
    f.rank                   = m.rank();
    f.degrees_of_freedom     = m.degrees_of_freedom();
    f.coefficients           = ptr(m.coefficients());
    f.standard_errors        = ptr(m.standard_errors());
    f.t_values               = ptr(m.t_values());
    f.p_values               = ptr(m.p_values());
    f.fitted                 = ptr(m.fitted_values());
    f.residuals              = ptr(m.residuals());
    f.leverage               = ptr(m.leverage());
    f.standardized_residuals = ptr(m.standardized_residuals());
    f.studentized_residuals  = ptr(m.studentized_residuals());
    f.cooks_distance         = ptr(m.cooks_distance());
    f.r_squared              = m.r_squared();
    f.adjusted_r_squared     = m.adjusted_r_squared();
    f.sigma                  = m.sigma();
    f.f_statistic            = m.f_statistic();
    f.f_p_value              = m.f_p_value();
    return f;
}

/// @brief Builds into a fresh plot through @p draw.
template <class F>
graphics::RPlot build_plot(F&& draw) {
    auto                      p = graphics::RPlot::create();
    graphics::detail::Builder b(p);
    base::check(draw(b.c()));
    return p;
}

} // namespace

LM::LM(const dstruct::DataFrame& data, const std::string& formula, LmOptions options) : formula_(formula) {
    fit(data, std::move(options));
}

void LM::initialise_matrix_design(const std::vector<double>& y, std::size_t rows,
                                   std::size_t cols, bool intercept) {
    if (cols == std::numeric_limits<std::size_t>::max() || (!intercept && cols == 0))
        throw std::invalid_argument("LM: matrix design requires at least one coefficient");
    linalg::regression_detail::validate_regression_inputs<double>(rows, cols + (intercept ? 1 : 0), y.size(), "LM");
    for (double value : y)
        if (!std::isfinite(value)) throw std::invalid_argument("LM: response must be finite");
    formula_ = Formula(intercept ? "y ~ ." : "y ~ . - 1");
    dstruct::DataFrame schema;
    schema.add_column("y", std::vector<double>{});
    for (std::size_t j = 0; j < cols; ++j)
        schema.add_column("V" + std::to_string(j + 1), std::vector<double>{});
    design_ = formula_.resolve(schema);
    matrix_input_ = true;
    response_ = y;
    fitted_rows_.resize(rows);
    std::iota(fitted_rows_.begin(), fitted_rows_.end(), std::size_t{0});
}

LM::LM(const std::vector<double>& y, const Mat<>& predictors, bool intercept)
    : formula_("y ~ 1") {
    initialise_matrix_design(y, predictors.rows(), predictors.cols(), intercept);
    design_matrix_ = linalg::DenseMatrix<double>(predictors.rows(), predictors.cols() + (intercept ? 1 : 0));
    for (std::size_t i = 0; i < predictors.rows(); ++i) {
        if (intercept) design_matrix_(i, 0) = 1;
        for (std::size_t j = 0; j < predictors.cols(); ++j) {
            const double value = predictors(i, j);
            if (!std::isfinite(value)) throw std::invalid_argument("LM: predictors must be finite");
            design_matrix_(i, j + (intercept ? 1 : 0)) = value;
        }
    }
    finish_fit({}, y, {});
}

LM::LM(const std::vector<double>& y, const SpMat<>& predictors, bool intercept,
       linalg::SparseLinearRegressionOptions options) : formula_("y ~ 1"), sparse_options_(options) {
    initialise_matrix_design(y, predictors.rows(), predictors.cols(), intercept);
    if (!(options.solver.tol > 0) || !std::isfinite(options.solver.tol))
        throw std::invalid_argument("LM: sparse solver tolerance must be finite and positive");
    const auto& source = predictors.storage();
    linalg::SparseCSR<double> design;
    design.nrows = predictors.rows();
    design.ncols = predictors.cols() + (intercept ? 1 : 0);
    design.row_ptr.push_back(0);
    for (std::size_t i = 0; i < predictors.rows(); ++i) {
        if (intercept) { design.col_idx.push_back(0); design.values.push_back(1); }
        for (std::size_t k = source.row_ptr[i]; k < source.row_ptr[i+1]; ++k) {
            if (!std::isfinite(source.values[k])) throw std::invalid_argument("LM: predictors must be finite");
            design.col_idx.push_back(source.col_idx[k] + (intercept ? 1 : 0));
            design.values.push_back(source.values[k]);
        }
        design.row_ptr.push_back(design.values.size());
    }
    sparse_design_matrix_ = std::move(design);
    finish_fit({}, y, {});
}

void LM::fit(const dstruct::DataFrame& data, LmOptions options) {
    options_       = options;
    design_        = formula_.resolve_with_contrasts(data, options_.contrasts);
    auto raw_design = design_.build_matrix(data, /*require_response=*/true);

    if (options_.weights_column) {
        if (!data.has_column(*options_.weights_column))
            throw std::invalid_argument("LM: weights column not found: " + *options_.weights_column);
        weights_.reserve(raw_design.used_row_indices.size());
        for (const auto row : raw_design.used_row_indices) {
            const auto w = data.optional_double_at(*options_.weights_column, row);
            if (!w) throw std::invalid_argument("LM: weights column has a null value in a fitted row");
            if (!(*w > 0.0)) throw std::invalid_argument("LM: weights must be strictly positive");
            weights_.push_back(*w);
        }
    }

    fitted_rows_   = raw_design.used_row_indices;
    design_matrix_ = raw_design.X;
    response_      = raw_design.y;
    if (!weights_.empty()) {
        for (std::size_t i = 0; i < design_matrix_.rows(); ++i) {
            const double s = std::sqrt(weights_[i]);
            for (std::size_t j = 0; j < design_matrix_.cols(); ++j) design_matrix_(i, j) *= s;
            response_[i] *= s;
        }
    }

    finish_fit({}, raw_design.y, raw_design.X.data());
}

void LM::finish_fit(linalg::LinearRegressionResult<double> /*result*/,
                    const std::vector<double>& y, std::vector<double> fitted) {
    // The C fit runs the regression itself; a nonempty @p fitted is the unweighted design X
    // (row-major) whose product with the coefficients gives the fitted values.
    const auto design = design_view(design_matrix_, sparse_design_matrix_);
    FitOwner   owner;
    base::check(datamunge_stats_lm_fit(&design, response_.data(), y.data(), weights_.empty() ? nullptr : weights_.data(),
                                       fitted.empty() ? nullptr : fitted.data(), design_.has_intercept ? 1 : 0,
                                       solver_of(sparse_options_), sparse_options_.use_jacobi ? 1 : 0, &owner.f));
    const auto& f = owner.f;
    const std::size_t n = f.observations, p = f.rank;
    coefficients_.assign(f.coefficients, f.coefficients + p);
    standard_errors_.assign(f.standard_errors, f.standard_errors + p);
    t_values_.assign(f.t_values, f.t_values + p);
    p_values_.assign(f.p_values, f.p_values + p);
    covariance_  = matrix_of(f.covariance, p);
    xtx_inverse_ = matrix_of(f.xtx_inverse, p);
    fitted_.assign(f.fitted, f.fitted + n);
    residuals_.assign(f.residuals, f.residuals + n);
    leverage_.assign(f.leverage, f.leverage + n);
    standardized_residuals_.assign(f.standardized_residuals, f.standardized_residuals + n);
    studentized_residuals_.assign(f.studentized_residuals, f.studentized_residuals + n);
    cooks_distance_.assign(f.cooks_distance, f.cooks_distance + n);
    sigma2_             = f.sigma2;
    sigma_              = f.sigma;
    r_squared_          = f.r_squared;
    adjusted_r_squared_ = f.adjusted_r_squared;
    f_statistic_        = f.f_statistic;
    f_p_value_          = f.f_p_value;
    observations_       = f.observations;
    degrees_of_freedom_ = f.degrees_of_freedom;
}

void LM::compute_diagnostics() {
    // Computed by datamunge_stats_lm_fit() with the fit (kept for the private declaration).
}

std::vector<LM::Interval> LM::confidence_intervals(double level) const {
    const std::size_t   p = coefficients_.size();
    std::vector<double> lower(p), upper(p);
    base::check(datamunge_stats_lm_confidence_intervals(coefficients_.data(), standard_errors_.data(), p,
                                                        degrees_of_freedom_, level, lower.data(), upper.data()));
    std::vector<Interval> out(p);
    for (std::size_t j = 0; j < p; ++j) out[j] = {lower[j], upper[j]};
    return out;
}

std::vector<AnovaRow> LM::anova() const {
    std::vector<AnovaRow> rows;
    if (design_.term_groups.empty()) return rows;
    std::vector<std::size_t> sizes;
    for (const auto& group : design_.term_groups) sizes.push_back(group.column_indices.size());
    std::vector<datamunge_stats_AnovaRow> c(sizes.size() + 1);
    const auto design = design_view(design_matrix_, sparse_design_matrix_);
    base::check(datamunge_stats_lm_anova(&design, response_.data(), design_.has_intercept ? 1 : 0, sizes.data(),
                                         sizes.size(), sigma2_, degrees_of_freedom_, solver_of(sparse_options_),
                                         sparse_options_.use_jacobi ? 1 : 0, c.data()));
    for (std::size_t g = 0; g < c.size(); ++g) {
        AnovaRow row;
        row.term               = g < sizes.size() ? design_.term_groups[g].label : "Residuals";
        row.degrees_of_freedom = c[g].degrees_of_freedom;
        row.sum_sq             = c[g].sum_sq;
        row.mean_sq            = c[g].mean_sq;
        row.f_value            = c[g].f_value;
        row.p_value            = c[g].p_value;
        rows.push_back(row);
    }
    return rows;
}

std::string LM::summary() const {
    std::vector<datamunge_text> names;
    names.reserve(design_.coefficient_names.size());
    for (const auto& name : design_.coefficient_names) names.push_back(base::text(name));
    const auto view = fit_view(*this);
    char*      text = nullptr;
    base::check(datamunge_stats_lm_summary(base::text(formula_.text()), names.data(), &view,
                                           design_.has_intercept ? 1 : 0, &text));
    std::string out(text);
    datamunge_free(text);
    return out;
}

void LM::print_summary(std::ostream& os) const { os << summary(); }

void LM::print_summary() const { print_summary(std::cout); }

void LM::validate_categorical_levels(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "LM::predict");
}

void LM::validate_matrix_prediction(std::size_t cols) const {
    if (!matrix_input_) throw std::invalid_argument("LM: matrix prediction requires a matrix-fitted model");
    if (cols != design_.columns.size()) throw std::invalid_argument("LM: prediction column count differs from training");
}

std::vector<double> LM::predict(const Mat<>& newdata) const {
    validate_matrix_prediction(newdata.cols());
    const std::size_t   m = newdata.rows(), k = newdata.cols();
    std::vector<double> x(m * k), result(m);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < k; ++j) x[i * k + j] = newdata(i, j);
    base::check(datamunge_stats_lm_predict_dense(x.data(), m, k, coefficients_.data(), has_intercept() ? 1 : 0,
                                                 result.data()));
    return result;
}

std::vector<double> LM::predict(const SpMat<>& newdata) const {
    validate_matrix_prediction(newdata.cols());
    std::vector<double> result(newdata.rows());
    const auto&         x = newdata.storage();
    base::check(datamunge_stats_lm_predict_sparse(x.row_ptr.data(), x.col_idx.data(), x.values.data(), newdata.rows(),
                                                  coefficients_.data(), has_intercept() ? 1 : 0, result.data()));
    return result;
}

std::vector<double> LM::predict(const dstruct::DataFrame& newdata) const {
    return predict(newdata, PredictionInterval::None).fit;
}

LmPrediction LM::predict(const dstruct::DataFrame& newdata, PredictionInterval interval, double level) const {
    validate_categorical_levels(newdata);
    auto              dm = design_.build_matrix(newdata, /*require_response=*/false);
    const std::size_t m  = dm.X.rows();
    const bool        with_interval = interval != PredictionInterval::None;
    std::vector<double> compact_fit(m), compact_se(with_interval ? m : 0), compact_lo(compact_se.size()),
        compact_hi(compact_se.size());
    base::check(datamunge_stats_lm_predict(dm.X.data().data(), m, dm.X.cols(), coefficients_.data(),
                                           xtx_inverse_.data().data(), sigma2_, degrees_of_freedom_,
                                           static_cast<datamunge_stats_PredictionInterval>(interval), level,
                                           compact_fit.data(), compact_se.data(), compact_lo.data(),
                                           compact_hi.data()));
    LmPrediction result;
    result.fit = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_fit);
    if (!with_interval) return result;
    result.se_fit = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_se);
    result.lower  = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_lo);
    result.upper  = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_hi);
    return result;
}

dstruct::DataFrame LM::predict_frame(const dstruct::DataFrame& newdata, PredictionInterval interval,
                                     double level) const {
    const auto pred = predict(newdata, interval, level);

    auto to_optional = [](const std::vector<double>& values) {
        std::vector<std::optional<double>> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i)
            out[i] = std::isnan(values[i]) ? std::nullopt : std::optional<double>(values[i]);
        return out;
    };

    dstruct::DataFrame out;
    out.add_column("fit", to_optional(pred.fit));
    if (interval != PredictionInterval::None) {
        out.add_column("se_fit", to_optional(pred.se_fit));
        out.add_column("lwr", to_optional(pred.lower));
        out.add_column("upr", to_optional(pred.upper));
    }
    return out;
}

double LM::log_likelihood() const {
    return datamunge_stats_lm_log_likelihood(weights_.data(), weights_.size(), observations_, rss());
}

double LM::aic() const { return datamunge_stats_lm_aic(log_likelihood(), rank()); }

double LM::bic() const { return datamunge_stats_lm_bic(log_likelihood(), observations_, rank()); }

dstruct::DataFrame LM::coefficient_frame(double level) const {
    const auto          ci = confidence_intervals(level);
    std::vector<double> lower(ci.size()), upper(ci.size());
    for (std::size_t j = 0; j < ci.size(); ++j) {
        lower[j] = ci[j].lower;
        upper[j] = ci[j].upper;
    }
    dstruct::DataFrame out;
    out.add_column("term", design_.coefficient_names);
    out.add_column("estimate", coefficients_);
    out.add_column("std_error", standard_errors_);
    out.add_column("t_value", t_values_);
    out.add_column("p_value", p_values_);
    out.add_column("lower", lower);
    out.add_column("upper", upper);
    return out;
}

dstruct::DataFrame LM::anova_frame() const {
    std::vector<std::string>           terms;
    std::vector<double>                df, sum_sq, mean_sq;
    std::vector<std::optional<double>> f_value, p_value;
    for (const auto& row : anova()) {
        const bool residual = row.term == "Residuals";
        terms.push_back(row.term);
        df.push_back(static_cast<double>(row.degrees_of_freedom));
        sum_sq.push_back(row.sum_sq);
        mean_sq.push_back(row.mean_sq);
        f_value.push_back(residual ? std::nullopt : std::optional<double>(row.f_value));
        p_value.push_back(residual ? std::nullopt : std::optional<double>(row.p_value));
    }
    dstruct::DataFrame out;
    out.add_column("term", terms);
    out.add_column("df", df);
    out.add_column("sum_sq", sum_sq);
    out.add_column("mean_sq", mean_sq);
    out.add_column("f_value", f_value);
    out.add_column("p_value", p_value);
    return out;
}

graphics::RPlot LM::plot_residuals_vs_fitted() const {
    const auto view = fit_view(*this);
    return build_plot([&](datamunge_plot_PlotBuilder* b) {
        return datamunge_stats_lm_plot_residuals_vs_fitted(b, &view, fitted_rows_.data());
    });
}

graphics::RPlot LM::plot_normal_qq() const {
    const auto view = fit_view(*this);
    return build_plot(
        [&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_lm_plot_normal_qq(b, &view, fitted_rows_.data()); });
}

graphics::RPlot LM::plot_scale_location() const {
    const auto view = fit_view(*this);
    return build_plot([&](datamunge_plot_PlotBuilder* b) {
        return datamunge_stats_lm_plot_scale_location(b, &view, fitted_rows_.data());
    });
}

graphics::RPlot LM::plot_residuals_vs_leverage() const {
    const auto view = fit_view(*this);
    return build_plot([&](datamunge_plot_PlotBuilder* b) {
        return datamunge_stats_lm_plot_residuals_vs_leverage(b, &view, fitted_rows_.data());
    });
}

graphics::RLayout LM::plot_diagnostics() const {
    auto fig = graphics::RLayout::create(2, 2);
    fig.add(plot_residuals_vs_fitted())
        .add(plot_normal_qq())
        .add(plot_scale_location())
        .add(plot_residuals_vs_leverage())
        .size(1100, 860)
        .fit_panels();
    return fig;
}

void LM::save_diagnostic_plots(const std::string& path_prefix) const {
    plot_residuals_vs_fitted().save(path_prefix + "_residuals_vs_fitted.svg");
    plot_normal_qq().save(path_prefix + "_normal_qq.svg");
    plot_scale_location().save(path_prefix + "_scale_location.svg");
    plot_residuals_vs_leverage().save(path_prefix + "_residuals_vs_leverage.svg");
}

NestedAnova anova(const LM& reduced, const LM& full) {
    datamunge_stats_NestedAnova c{};
    base::check(datamunge_stats_lm_nested_anova(reduced.observations(), reduced.degrees_of_freedom(), reduced.rss(),
                                                full.observations(), full.degrees_of_freedom(), full.rss(), &c));
    NestedAnova out;
    out.reduced_df  = c.reduced_df;
    out.full_df     = c.full_df;
    out.reduced_rss = c.reduced_rss;
    out.full_rss    = c.full_rss;
    out.df          = c.df;
    out.sum_sq      = c.sum_sq;
    out.f_value     = c.f_value;
    out.p_value     = c.p_value;
    return out;
}

} // namespace datamunge::stats
