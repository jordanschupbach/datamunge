/// @file quantile_regression.cpp
/// @brief QuantileRegression wrapper: formula resolution, the weights column, prediction, the
///        summary and the quantile process; the solvers, dual solution and standard errors come
///        from the C API (quantile_regression.h).

#include <datamunge/stats/quantile_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/quantile_regression.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief The dense matrix type used throughout.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a row-major DenseMatrix.
datamunge_cmat_f64 cmat(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief The C options of @p options (the weights column is resolved by the caller).
datamunge_stats_QuantileRegressionOptions c_options(const QuantileRegressionOptions& options) {
    datamunge_stats_QuantileRegressionOptions o;
    o.quantile           = options.quantile;
    o.rho                = options.rho;
    o.max_iterations     = options.max_iterations;
    o.absolute_tolerance = options.absolute_tolerance;
    o.relative_tolerance = options.relative_tolerance;
    o.adaptive_rho       = options.adaptive_rho ? 1 : 0;
    o.method             = options.method == QuantileRegressionMethod::Simplex ? DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX
                                                                               : DATAMUNGE_STATS_QUANTILE_REGRESSION_ADMM;
    return o;
}

/// @brief Formats a number with fixed precision.
/// @param value  The number.
/// @param digits  Digits after the point.
/// @return The text.
std::string fixed(double value, int digits) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << value;
    return out.str();
}

} // namespace

double check_loss(double residual, double tau) { return datamunge_stats_check_loss(residual, tau); }

double hall_sheather_bandwidth(double tau, std::size_t n, double alpha) {
    double out = 0.0;
    base::check(datamunge_stats_hall_sheather_bandwidth(tau, n, alpha, &out));
    return out;
}

double bofinger_bandwidth(double tau, std::size_t n) {
    double out = 0.0;
    base::check(datamunge_stats_bofinger_bandwidth(tau, n, &out));
    return out;
}

QuantileRegression::QuantileRegression(const dstruct::DataFrame& data, const std::string& formula,
                                       QuantileRegressionOptions options)
    : formula_(formula), options_(std::move(options)) {
    fit(data);
}

void QuantileRegression::fit(const dstruct::DataFrame& data) {
    const auto options = c_options(options_);
    base::check(datamunge_stats_QuantileRegressionOptions_validate(&options));

    design_   = formula_.resolve(data);
    auto raw  = design_.build_matrix(data, /*require_response=*/true);
    observations_   = raw.X.rows();
    const auto cols = raw.X.cols();
    if (observations_ == 0 || cols == 0)
        throw std::invalid_argument("QuantileRegression: the resolved design matrix is empty");
    if (observations_ < cols)
        throw std::invalid_argument("QuantileRegression: require at least as many observations as coefficients");

    weights_.assign(observations_, 1.0);
    if (options_.weights_column) {
        if (!data.has_column(*options_.weights_column))
            throw std::invalid_argument("QuantileRegression: weights column not found: "
                                        + *options_.weights_column);
        for (std::size_t i = 0; i < observations_; ++i) {
            const auto weight = data.optional_double_at(*options_.weights_column, raw.used_row_indices[i]);
            if (!weight)
                throw std::invalid_argument(
                    "QuantileRegression: weights column has a null value in a fitted row");
            if (!(*weight > 0.0) || !std::isfinite(*weight))
                throw std::invalid_argument("QuantileRegression: weights must be finite and strictly positive");
            weights_[i] = *weight;
        }
    }

    x_         = std::move(raw.X);
    y_         = std::move(raw.y);
    used_rows_ = std::move(raw.used_row_indices);

    struct FitGuard {
        datamunge_stats_QuantileRegressionFit fit{};
        ~FitGuard() { datamunge_stats_QuantileRegressionFit_free(&fit); }
    } guard;
    base::check(datamunge_stats_quantile_regression_fit(&options, cmat(x_), y_.data(), weights_.data(), &guard.fit));
    const auto& result    = guard.fit;
    coefficients_.assign(result.coefficients, result.coefficients + result.p);
    fitted_.assign(result.fitted, result.fitted + result.n);
    residuals_.assign(result.residuals, result.residuals + result.n);
    dual_.assign(result.dual, result.dual + result.n);
    basis_.assign(result.basis, result.basis + result.basis_size);
    objective_            = result.objective;
    pseudo_r_squared_     = result.pseudo_r_squared;
    iterations_           = result.iterations;
    converged_            = result.converged != 0;
    primal_residual_norm_ = result.primal_residual_norm;
    dual_residual_norm_   = result.dual_residual_norm;
}

void QuantileRegression::validate_categorical_levels(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "QuantileRegression::predict");
}

std::vector<double> QuantileRegression::predict(const dstruct::DataFrame& newdata) const {
    validate_categorical_levels(newdata);
    const auto matrix = design_.build_matrix(newdata, /*require_response=*/false);
    return matrix.X * coefficients_;
}

QuantileCoefficientTable QuantileRegression::coefficient_table(QuantileStandardErrors method, double level,
                                                               std::size_t replications, std::uint64_t seed) const {
    QuantileCoefficientTable table;
    table.names    = design_.coefficient_names;
    table.estimate = coefficients_;
    table.method   = method;
    table.level    = level;
    const int c_method = method == QuantileStandardErrors::Bootstrap ? DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP
                         : method == QuantileStandardErrors::IID     ? DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_IID
                                                                     : DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_NID;
    const auto options = c_options(options_);
    struct TableGuard {
        datamunge_stats_QuantileCoefficientTable table{};
        ~TableGuard() { datamunge_stats_QuantileCoefficientTable_free(&table); }
    } guard;
    base::check(datamunge_stats_quantile_regression_coefficient_table(
        &options, cmat(x_), y_.data(), weights_.data(), coefficients_.data(), residuals_.data(), c_method, level,
        replications, seed, &guard.table));
    const auto& c        = guard.table;
    const std::size_t p  = c.p;
    table.std_error.assign(c.std_error, c.std_error + p);
    table.t_value.assign(c.t_value, c.t_value + p);
    table.p_value.assign(c.p_value, c.p_value + p);
    table.lower.assign(c.lower, c.lower + p);
    table.upper.assign(c.upper, c.upper + p);
    table.bandwidth          = c.bandwidth;
    table.replications       = c.replications;
    table.degrees_of_freedom = c.degrees_of_freedom;
    return table;
}

std::string QuantileRegression::summary() const {
    std::ostringstream out;
    out << "Call:\nquantile_regression(formula = " << formula_.text()
        << ", quantile = " << options_.quantile << ")\n\n";
    out << "Coefficients:\n";
    out << std::left << std::setw(22) << "" << std::right << std::setw(14) << "Estimate" << "\n";
    for (std::size_t i = 0; i < coefficients_.size(); ++i)
        out << std::left << std::setw(22) << design_.coefficient_names[i] << std::right << std::setw(14)
            << fixed(coefficients_[i], 6) << "\n";
    out << "\nQuantile: " << options_.quantile << "\n";
    out << "Objective (check loss): " << fixed(objective_, 6) << "\n";
    out << "Pseudo R-squared: " << fixed(pseudo_r_squared_, 6) << "\n";
    if (options_.method == QuantileRegressionMethod::Simplex)
        out << "Simplex pivots: " << iterations_ << "\n";
    else
        out << "ADMM iterations: " << iterations_ << "\n";
    out << "Converged: " << (converged_ ? "yes" : "no") << "\n";
    return out.str();
}

void QuantileRegression::print_summary(std::ostream& os) const { os << summary(); }

void QuantileRegression::print_summary() const { print_summary(std::cout); }

QuantileProcess quantile_process(const dstruct::DataFrame& data, const std::string& formula,
                                 const std::vector<double>& quantiles, QuantileRegressionOptions options,
                                 QuantileStandardErrors method, double level) {
    if (quantiles.empty()) throw std::invalid_argument("quantile_process: no quantile levels given");
    QuantileProcess process;
    process.quantiles = quantiles;
    process.level     = level;
    for (const double tau : quantiles) {
        options.quantile = tau;
        const QuantileRegression model(data, formula, options);
        const auto               table = model.coefficient_table(method, level);
        if (process.names.empty()) process.names = table.names;
        process.coefficients.push_back(table.estimate);
        process.std_error.push_back(table.std_error);
        process.lower.push_back(table.lower);
        process.upper.push_back(table.upper);
    }
    return process;
}

} // namespace datamunge::stats
