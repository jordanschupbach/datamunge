/// @file lmm.cpp
/// @brief LMM wrapper: formula parsing, DataFrame access and group labelling; the profiled
///        (RE)ML criterion, the search over \f$\theta\f$ and every estimate come from the C API
///        (lmm.h).

#include <datamunge/stats/lmm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/mixed_model_formula.hpp>
#include <datamunge/stats/lmm.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

using linalg::DenseMatrix;

/// @brief Locates the `( ... | group )` term in a mixed-model formula.
using detail::find_random_effect_span;
/// @brief Trims surrounding whitespace.
using detail::mixed_model_trim;
/// @brief Parses the random-effect terms left of `|`.
using detail::parse_random_effect_rhs;
using detail::RandomEffectSpec;

/// @brief Read-only C view of a row-major DenseMatrix.
datamunge_cmat_f64 cmat(const DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief The C model over the fitted design (borrowed; @p groups is the number of groups).
datamunge_stats_LMMData lmm_data(const DenseMatrix<double>& X, const std::vector<double>& y, const DenseMatrix<double>& Z,
                                 const std::vector<std::size_t>& group_index, const std::size_t groups, const bool reml) {
    datamunge_stats_LMMData data;
    data.x = cmat(X);
    data.y = y.data();
    data.z = cmat(Z);
    data.group_index = group_index.data();
    data.num_groups = groups;
    data.reml = reml ? 1 : 0;
    return data;
}

/// @brief Owns a C fit.
using FitHandle = std::unique_ptr<datamunge_stats_LMMFit, decltype([](datamunge_stats_LMMFit* f) {
                                      datamunge_stats_LMMFit_free(f);
                                      delete f;
                                  })>;

} // namespace

LMM::LMM(const dstruct::DataFrame& data, const std::string& formula, LMMOptions options)
    : formula_text_(formula), fixed_formula_("y ~ 1"), options_(options) {
    fit(data);
}

void LMM::fit(const dstruct::DataFrame& data) {
    const auto span = find_random_effect_span(formula_text_);
    if (!span.has_value())
        throw std::invalid_argument("LMM: formula must contain exactly one random-effects term '(... | group)'");
    const std::size_t pipe_pos = span->content.find('|');
    if (pipe_pos == std::string::npos) throw std::invalid_argument("LMM: random-effects term must contain '|'");
    const std::string random_rhs = mixed_model_trim(span->content.substr(0, pipe_pos));
    group_variable_ = mixed_model_trim(span->content.substr(pipe_pos + 1));
    if (group_variable_.empty()) throw std::invalid_argument("LMM: missing grouping variable after '|'");

    const RandomEffectSpec spec = parse_random_effect_rhs(random_rhs);
    random_intercept_ = spec.intercept;
    random_slope_vars_ = spec.slope_vars;
    if (!random_intercept_ && random_slope_vars_.empty())
        throw std::invalid_argument("LMM: random-effects term has no terms (no intercept, no slopes)");

    std::string fixed_text = formula_text_;
    fixed_text.erase(span->start, span->end - span->start + 1);
    fixed_text = mixed_model_trim(fixed_text);
    if (!fixed_text.empty() && fixed_text.back() == '+') {
        fixed_text.pop_back();
        fixed_text = mixed_model_trim(fixed_text);
    }
    if (!fixed_text.empty() && fixed_text.back() == '~') fixed_text += " 1";

    fixed_formula_ = Formula(fixed_text);
    design_ = fixed_formula_.resolve(data);
    const auto design_data = design_.build_matrix(data, /*require_response=*/true);

    if (!data.has_column(group_variable_))
        throw std::invalid_argument("LMM: grouping column '" + group_variable_ + "' not found");
    for (const auto& v : random_slope_vars_) {
        if (!data.has_column(v)) throw std::invalid_argument("LMM: random-slope column '" + v + "' not found");
        if (data.column_type(v) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("LMM: random-slope column '" + v + "' must be numeric");
    }

    // Further drop rows (already restricted to fixed-formula complete cases) with a null
    // group or random-slope value, matching na.omit semantics across every model variable.
    std::vector<std::size_t> final_rows;
    std::vector<std::size_t> final_positions;
    for (std::size_t i = 0; i < design_data.used_row_indices.size(); ++i) {
        const std::size_t row = design_data.used_row_indices[i];
        if (data.is_null(group_variable_, row)) continue;
        bool ok = true;
        for (const auto& v : random_slope_vars_) {
            if (data.is_null(v, row)) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        final_rows.push_back(row);
        final_positions.push_back(i);
    }

    const std::size_t n = final_rows.size();
    const std::size_t p = design_data.X.cols();
    if (n <= p) throw std::invalid_argument("LMM: not enough complete observations to fit the fixed effects");

    design_matrix_ = DenseMatrix<double>(n, p, 0.0);
    response_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) design_matrix_(i, j) = design_data.X(final_positions[i], j);
        response_[i] = design_data.y[final_positions[i]];
    }

    const std::size_t q = (random_intercept_ ? 1 : 0) + random_slope_vars_.size();
    random_effect_names_.clear();
    if (random_intercept_) random_effect_names_.emplace_back("(Intercept)");
    for (const auto& v : random_slope_vars_) random_effect_names_.push_back(v);

    const bool group_is_numeric = data.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric;
    random_effect_design_ = DenseMatrix<double>(n, q, 0.0);
    group_index_.assign(n, 0);
    group_labels_.clear();
    std::unordered_map<std::string, std::size_t> group_lookup;

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t row = final_rows[i];
        std::string key;
        if (group_is_numeric) {
            std::ostringstream oss;
            oss << data.double_at(group_variable_, row);
            key = oss.str();
        } else {
            key = data.string_at(group_variable_, row);
        }
        const auto it = group_lookup.find(key);
        std::size_t gidx;
        if (it == group_lookup.end()) {
            gidx = group_labels_.size();
            group_labels_.push_back(key);
            group_lookup.emplace(key, gidx);
        } else {
            gidx = it->second;
        }
        group_index_[i] = gidx;

        std::size_t col = 0;
        if (random_intercept_) random_effect_design_(i, col++) = 1.0;
        for (const auto& v : random_slope_vars_) random_effect_design_(i, col++) = data.double_at(v, row);
    }

    if (group_labels_.size() < 2)
        throw std::invalid_argument("LMM: grouping factor '" + group_variable_ + "' must have at least 2 distinct levels");

    group_rows_.assign(group_labels_.size(), {});
    for (std::size_t i = 0; i < n; ++i) group_rows_[group_index_[i]].push_back(i);

    observations_ = n;

    const datamunge_stats_LMMData c_data = lmm_data(design_matrix_, response_, random_effect_design_, group_index_,
                                                    group_labels_.size(), options_.reml);
    datamunge_stats_LMMOptions c_options;
    c_options.reml = options_.reml ? 1 : 0;
    c_options.de_population_size = options_.de_population_size;
    c_options.de_max_generations = options_.de_max_generations;
    c_options.theta_bound = options_.theta_bound;
    c_options.seed = options_.seed;
    FitHandle fit(new datamunge_stats_LMMFit{});
    base::check(datamunge_stats_lmm_fit(&c_data, &c_options, fit.get()));

    const std::size_t groups = group_labels_.size();
    const std::size_t n_theta = q * (q + 1) / 2;
    theta_.assign(fit->theta, fit->theta + n_theta);
    lambda_ = DenseMatrix<double>(q, q, 0.0);
    std::copy(fit->lambda, fit->lambda + q * q, lambda_.data().begin());
    coefficients_.assign(fit->coefficients, fit->coefficients + p);
    sigma2_ = fit->sigma2;
    sigma_ = fit->sigma;
    deviance_ = fit->deviance;
    fixed_effect_covariance_ = DenseMatrix<double>(p, p, 0.0);
    std::copy(fit->fixed_effect_covariance, fit->fixed_effect_covariance + p * p, fixed_effect_covariance_.data().begin());
    standard_errors_.assign(fit->standard_errors, fit->standard_errors + p);
    z_values_.assign(fit->z_values, fit->z_values + p);
    p_values_.assign(fit->p_values, fit->p_values + p);
    random_effect_covariance_ = DenseMatrix<double>(q, q, 0.0);
    std::copy(fit->random_effect_covariance, fit->random_effect_covariance + q * q,
              random_effect_covariance_.data().begin());
    random_effects_.assign(groups, std::vector<double>(q, 0.0));
    conditional_variances_.assign(groups, std::vector<double>(q, 0.0));
    for (std::size_t g = 0; g < groups; ++g) {
        std::copy(fit->random_effects + g * q, fit->random_effects + (g + 1) * q, random_effects_[g].begin());
        std::copy(fit->conditional_variances + g * q, fit->conditional_variances + (g + 1) * q,
                  conditional_variances_[g].begin());
    }
    fitted_.assign(fit->fitted, fit->fitted + n);
    residuals_.assign(fit->residuals, fit->residuals + n);
}

double LMM::residual_variance_at(const std::vector<double>& theta) const {
    const auto data = lmm_data(design_matrix_, response_, random_effect_design_, group_index_, group_labels_.size(),
                               options_.reml);
    double out = 0.0;
    base::check(datamunge_stats_lmm_residual_variance_at(&data, theta.data(), theta.size(), &out));
    return out;
}

std::vector<double> LMM::marginal_fitted_values() const {
    std::vector<double> out(response_.size(), 0.0);
    datamunge_stats_lmm_marginal_fitted_values(cmat(design_matrix_), coefficients_.data(), out.data());
    return out;
}

std::vector<std::vector<double>> LMM::group_least_squares_effects() const {
    const std::size_t q = random_effect_names_.size();
    const auto data = lmm_data(design_matrix_, response_, random_effect_design_, group_index_, group_labels_.size(),
                               options_.reml);
    std::vector<double> flat(group_rows_.size() * q);
    base::check(datamunge_stats_lmm_group_least_squares_effects(&data, coefficients_.data(), flat.data()));
    std::vector<std::vector<double>> out(group_rows_.size());
    for (std::size_t g = 0; g < out.size(); ++g) out[g].assign(flat.begin() + g * q, flat.begin() + (g + 1) * q);
    return out;
}

double LMM::deviance_at(const std::vector<double>& theta) const {
    const auto data = lmm_data(design_matrix_, response_, random_effect_design_, group_index_, group_labels_.size(),
                               options_.reml);
    double out = 0.0;
    base::check(datamunge_stats_lmm_deviance_at(&data, theta.data(), theta.size(), &out));
    return out;
}

dstruct::DataFrame LMM::coefficient_frame() const {
    dstruct::DataFrame out;
    out.add_column("term", design_.coefficient_names);
    out.add_column("estimate", coefficients_);
    out.add_column("std_error", standard_errors_);
    out.add_column("z_value", z_values_);
    out.add_column("p_value", p_values_);
    return out;
}

dstruct::DataFrame LMM::random_effects_frame() const {
    dstruct::DataFrame out;
    out.add_column(group_variable_, group_labels_);
    std::vector<double> sizes;
    for (const auto& rows : group_rows_) sizes.push_back(static_cast<double>(rows.size()));
    out.add_column("n", sizes);
    for (std::size_t k = 0; k < random_effect_names_.size(); ++k) {
        std::vector<double> col;
        for (const auto& b : random_effects_) col.push_back(b[k]);
        out.add_column(random_effect_names_[k], col);
    }
    return out;
}

std::vector<double> LMM::random_effect_std_devs() const {
    std::vector<double> sd(random_effect_covariance_.rows());
    datamunge_stats_lmm_random_effect_std_devs(cmat(random_effect_covariance_), sd.data());
    return sd;
}

double LMM::random_effect_correlation(const std::size_t i, const std::size_t j) const {
    double out = 0.0;
    base::check(datamunge_stats_lmm_random_effect_correlation(cmat(random_effect_covariance_), i, j, &out));
    return out;
}

double LMM::aic() const {
    return datamunge_stats_lmm_aic(deviance_, coefficients_.size(), random_effect_names_.size());
}

double LMM::bic() const {
    return datamunge_stats_lmm_bic(deviance_, coefficients_.size(), random_effect_names_.size(), observations_);
}

std::string LMM::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void LMM::print_summary() const { print_summary(std::cout); }

void LMM::print_summary(std::ostream& os) const {
    const std::size_t q = random_effect_names_.size();
    os << "Linear mixed model fit by " << (options_.reml ? "REML" : "ML") << "\n";
    os << "Formula: " << formula_text_ << "\n\n";

    os << "  AIC       BIC    logLik  deviance\n";
    os << std::fixed << std::setprecision(1);
    os << ' ' << std::setw(8) << aic() << ' ' << std::setw(8) << bic() << ' ' << std::setw(8) << log_likelihood() << ' '
       << std::setw(8) << deviance_ << "\n\n";

    const auto sd = random_effect_std_devs();
    os << "Random effects:\n";
    os << ' ' << std::left << std::setw(9) << "Groups" << std::setw(13) << "Name" << std::right << std::setw(10)
       << "Variance" << std::setw(10) << "Std.Dev." << std::setw(9) << "Corr" << "\n";
    os << std::setprecision(4);
    for (std::size_t i = 0; i < q; ++i) {
        os << ' ' << std::left << std::setw(9) << (i == 0 ? group_variable_ : std::string()) << std::setw(13)
           << random_effect_names_[i] << std::right << std::setw(10) << random_effect_covariance_(i, i) << std::setw(10)
           << sd[i];
        for (std::size_t j = 0; j < i; ++j) os << std::setw(9) << random_effect_correlation(i, j);
        os << "\n";
    }
    os << ' ' << std::left << std::setw(22) << "Residual" << std::right << std::setw(10) << sigma2_ << std::setw(10)
       << sigma_ << "\n";
    os << "Number of obs: " << observations_ << ", groups: " << group_variable_ << ", " << group_labels_.size() << "\n\n";

    os << "Fixed effects:\n";
    os << std::left << std::setw(16) << "" << std::right << std::setw(12) << "Estimate" << std::setw(12) << "Std.Error"
       << std::setw(10) << "z value" << std::setw(12) << "Pr(>|z|)" << "\n";
    for (std::size_t j = 0; j < coefficients_.size(); ++j) {
        os << std::left << std::setw(16) << design_.coefficient_names[j] << std::right << std::setw(12) << coefficients_[j]
           << std::setw(12) << standard_errors_[j] << std::setw(10) << z_values_[j] << std::setw(12) << p_values_[j] << "\n";
    }
}

std::vector<double> LMM::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "LMM::predict");
    const auto design_data = design_.build_matrix(newdata, /*require_response=*/false);
    const std::size_t p = coefficients_.size();
    const std::size_t q = random_effect_names_.size();

    std::unordered_map<std::string, std::size_t> group_lookup;
    for (std::size_t g = 0; g < group_labels_.size(); ++g) group_lookup.emplace(group_labels_[g], g);

    const bool group_is_numeric =
        newdata.has_column(group_variable_) && newdata.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric;

    std::vector<double> preds(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < design_data.used_row_indices.size(); ++i) {
        const std::size_t row = design_data.used_row_indices[i];
        double fit = 0.0;
        for (std::size_t j = 0; j < p; ++j) fit += design_data.X(i, j) * coefficients_[j];

        if (newdata.has_column(group_variable_) && !newdata.is_null(group_variable_, row)) {
            std::string key;
            if (group_is_numeric) {
                std::ostringstream oss;
                oss << newdata.double_at(group_variable_, row);
                key = oss.str();
            } else {
                key = newdata.string_at(group_variable_, row);
            }
            const auto it = group_lookup.find(key);
            if (it != group_lookup.end()) {
                const auto& b = random_effects_[it->second];
                std::size_t col = 0;
                if (random_intercept_) fit += b[col++];
                for (const auto& v : random_slope_vars_) {
                    if (newdata.has_column(v) && !newdata.is_null(v, row)) fit += newdata.double_at(v, row) * b[col];
                    ++col;
                }
            }
        }
        (void)q;
        preds[row] = fit;
    }
    return preds;
}

} // namespace datamunge::stats
