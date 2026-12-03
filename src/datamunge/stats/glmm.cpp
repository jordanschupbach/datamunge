/// @file glmm.cpp
/// @brief GLMM wrapper: formula parsing, DataFrame access, group labelling, summaries and
///        prediction frames; the PQL iterations, the working criterion, the theta search and
///        every estimate come from the C API (glmm.h).
#include <algorithm>
#include <cmath>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/mixed_model_formula.hpp>
#include <datamunge/stats/glmm.h>
#include <datamunge/stats/glmm.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace datamunge::stats {

/// @brief Formula helpers and C conversions private to this file.
namespace {

using linalg::DenseMatrix;

/// @brief Imports the parser for a single parenthesized random-effects term.
/// @param text Complete mixed-model formula.
/// @return Located random-term span, or no span.
using detail::find_random_effect_span;
/// @brief Imports whitespace trimming for formula substrings.
/// @param s Formula substring.
/// @return Trimmed owned string.
using detail::mixed_model_trim;
/// @brief Imports the intercept/plain-slope random-design grammar.
/// @param rhs Content before the grouping pipe.
/// @return Parsed intercept and numeric slope names.
using detail::parse_random_effect_rhs;
/// @brief Parsed random-term representation from the shared grammar.
using detail::RandomEffectSpec;

/// @brief The C family of the same value.
datamunge_stats_GLMMFamily c_family(const GLMMFamily family) {
  return static_cast<datamunge_stats_GLMMFamily>(family);
}

/// @brief Stable conditional inverse link (C).
double inverse_link(const GLMMFamily family, const double eta) {
  return datamunge_stats_glmm_inverse_link(c_family(family), eta);
}

/// @brief Read-only C view of a row-major DenseMatrix.
datamunge_cmat_f64 cmat(const DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief The C options of @p options.
datamunge_stats_GLMMOptions c_options(const GLMMOptions& options) {
  datamunge_stats_GLMMOptions o      = datamunge_stats_GLMMOptions_default();
  o.family                           = c_family(options.family);
  o.max_iterations                   = options.max_iterations;
  o.tol                              = options.tol;
  o.de_population_size               = options.de_population_size;
  o.de_max_generations               = options.de_max_generations;
  o.theta_bound                      = options.theta_bound;
  o.seed                             = options.seed;
  o.has_fixed_random_intercept_sd    = options.fixed_random_intercept_sd.has_value() ? 1 : 0;
  o.fixed_random_intercept_sd        = options.fixed_random_intercept_sd.value_or(0.0);
  return o;
}

/// @brief The C model over the retained design (borrowed).
datamunge_stats_GLMMData glmm_data(
    const DenseMatrix<double>&      X,
    const std::vector<double>&      y,
    const DenseMatrix<double>&      Z,
    const std::vector<std::size_t>& group_index,
    const std::size_t               groups,
    const GLMMFamily                family,
    const bool                      has_intercept) {
  datamunge_stats_GLMMData data;
  data.x             = cmat(X);
  data.y             = y.data();
  data.z             = cmat(Z);
  data.group_index   = group_index.data();
  data.num_groups    = groups;
  data.family        = c_family(family);
  data.has_intercept = has_intercept ? 1 : 0;
  return data;
}

/// @brief Concatenates per-group effect vectors row-major (num_groups x q).
std::vector<double> flatten(const std::vector<std::vector<double>>& effects) {
  std::vector<double> out;
  for (const auto& e : effects)
    out.insert(out.end(), e.begin(), e.end());
  return out;
}

/// @brief Exact printable group key, avoiding six-digit numeric-key collisions.
/// @param data Frame with the grouping column.
/// @param column Grouping column name.
/// @param row Non-null grouping row.
/// @return Owned string key; nonfinite numeric groups are rejected.
std::string group_key(const dstruct::DataFrame& data, const std::string& column, std::size_t row) {
  if (data.column_type(column) == dstruct::DataFrame::ColumnType::String)
    return data.string_at(column, row);
  const double value = data.double_at(column, row);
  if (!std::isfinite(value))
    throw std::invalid_argument("GLMM: numeric groups must be finite");
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10)
      << (value == 0.0 ? 0.0 : value);
  return out.str();
}

/// @brief Owns a C fit.
using FitHandle = std::unique_ptr<datamunge_stats_GLMMFit, decltype([](datamunge_stats_GLMMFit* f) {
                                    datamunge_stats_GLMMFit_free(f);
                                    delete f;
                                  })>;

} // namespace

GLMM::GLMM(const dstruct::DataFrame& data, const std::string& formula, GLMMOptions options)
    : formula_text_(formula), fixed_formula_("y ~ 1"), options_(options) {
  fit(data);
}

std::string GLMM::family() const {
  switch (options_.family) {
    case GLMMFamily::Binomial:
      return "binomial";
    case GLMMFamily::Poisson:
      return "poisson";
  }
  return "unknown";
}

void GLMM::fit(const dstruct::DataFrame& data) {
  const datamunge_stats_GLMMOptions copts = c_options(options_);
  base::check(datamunge_stats_glmm_check_options(&copts));
  const auto span = find_random_effect_span(formula_text_);
  if (!span.has_value())
    throw std::invalid_argument(
        "GLMM: formula must contain exactly one random-effects term '(... | group)'");
  const std::size_t pipe_pos = span->content.find('|');
  if (pipe_pos == std::string::npos)
    throw std::invalid_argument("GLMM: random-effects term must contain '|'");
  const std::string random_rhs = mixed_model_trim(span->content.substr(0, pipe_pos));
  group_variable_              = mixed_model_trim(span->content.substr(pipe_pos + 1));
  if (group_variable_.empty())
    throw std::invalid_argument("GLMM: missing grouping variable after '|'");

  const RandomEffectSpec spec = parse_random_effect_rhs(random_rhs);
  random_intercept_           = spec.intercept;
  random_slope_vars_          = spec.slope_vars;
  if (!random_intercept_ && random_slope_vars_.empty())
    throw std::invalid_argument("GLMM: random-effects term has no terms (no intercept, no slopes)");

  std::string fixed_text = formula_text_;
  fixed_text.erase(span->start, span->end - span->start + 1);
  fixed_text = mixed_model_trim(fixed_text);
  if (!fixed_text.empty() && fixed_text.back() == '+') {
    fixed_text.pop_back();
    fixed_text = mixed_model_trim(fixed_text);
  }
  if (!fixed_text.empty() && fixed_text.back() == '~')
    fixed_text += " 1";

  fixed_formula_         = Formula(fixed_text);
  design_                = fixed_formula_.resolve(data);
  const auto design_data = design_.build_matrix(data, /*require_response=*/true);

  if (!data.has_column(group_variable_))
    throw std::invalid_argument("GLMM: grouping column '" + group_variable_ + "' not found");
  for (const auto& v : random_slope_vars_) {
    if (!data.has_column(v))
      throw std::invalid_argument("GLMM: random-slope column '" + v + "' not found");
    if (data.column_type(v) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("GLMM: random-slope column '" + v + "' must be numeric");
  }

  std::vector<std::size_t> final_rows;
  std::vector<std::size_t> final_positions;
  for (std::size_t i = 0; i < design_data.used_row_indices.size(); ++i) {
    const std::size_t row = design_data.used_row_indices[i];
    if (data.is_null(group_variable_, row))
      continue;
    bool ok = true;
    for (const auto& v : random_slope_vars_) {
      if (data.is_null(v, row)) {
        ok = false;
        break;
      }
    }
    if (!ok)
      continue;
    final_rows.push_back(row);
    final_positions.push_back(i);
  }

  const std::size_t n = final_rows.size();
  const std::size_t p = design_data.X.cols();
  if (p == 0 || n <= p)
    throw std::invalid_argument("GLMM: not enough complete observations to fit the fixed effects");

  fitted_rows_   = final_rows;
  design_matrix_ = DenseMatrix<double>(n, p, 0.0);
  response_.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < p; ++j) {
      const double v = design_data.X(final_positions[i], j);
      if (!std::isfinite(v))
        throw std::invalid_argument("GLMM: fixed design must be finite");
      design_matrix_(i, j) = v;
    }
    response_[i] = design_data.y[final_positions[i]];
  }
  base::check(datamunge_stats_glmm_validate_response(c_family(options_.family), response_.data(), n));

  if (options_.fixed_random_intercept_sd && (!random_intercept_ || !random_slope_vars_.empty()))
    throw std::invalid_argument(
        "GLMM: a known intercept SD requires random-intercept-only structure");
  const std::size_t q = (random_intercept_ ? 1 : 0) + random_slope_vars_.size();
  random_effect_names_.clear();
  if (random_intercept_)
    random_effect_names_.emplace_back("(Intercept)");
  for (const auto& v : random_slope_vars_)
    random_effect_names_.push_back(v);

  group_is_numeric_ = data.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric;
  random_effect_design_ = DenseMatrix<double>(n, q, 0.0);
  group_index_.assign(n, 0);
  group_labels_.clear();
  std::unordered_map<std::string, std::size_t> group_lookup;

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t row = final_rows[i];
    const std::string key = group_key(data, group_variable_, row);
    const auto        it  = group_lookup.find(key);
    std::size_t       gidx;
    if (it == group_lookup.end()) {
      gidx = group_labels_.size();
      group_labels_.push_back(key);
      group_lookup.emplace(key, gidx);
    } else {
      gidx = it->second;
    }
    group_index_[i] = gidx;

    std::size_t col = 0;
    if (random_intercept_)
      random_effect_design_(i, col++) = 1.0;
    for (const auto& v : random_slope_vars_) {
      const double value = data.double_at(v, row);
      if (!std::isfinite(value))
        throw std::invalid_argument("GLMM: random slopes must be finite");
      random_effect_design_(i, col++) = value;
    }
  }

  if (group_labels_.size() < 2)
    throw std::invalid_argument(
        "GLMM: grouping factor '" + group_variable_ + "' must have at least 2 distinct levels");

  group_rows_.assign(group_labels_.size(), {});
  for (std::size_t i = 0; i < n; ++i)
    group_rows_[group_index_[i]].push_back(i);

  observations_ = n;

  // Penalized quasi-likelihood: outer relinearization and inner theta search, in C.
  const std::size_t groups  = group_labels_.size();
  const std::size_t n_theta = q * (q + 1) / 2;
  const auto        c_data  = glmm_data(design_matrix_, response_, random_effect_design_, group_index_,
                                        groups, options_.family, design_.has_intercept);
  FitHandle         fit(new datamunge_stats_GLMMFit{});
  base::check(datamunge_stats_glmm_fit(&c_data, &copts, fit.get()));

  const std::size_t states = fit->iterations + 1;
  iterations_used_         = fit->iterations;
  converged_               = fit->converged != 0;
  covariance_at_boundary_  = fit->covariance_at_boundary != 0;
  deviance_                = fit->working_criterion;
  lambda_                  = DenseMatrix<double>(q, q, 0.0);
  std::copy(fit->lambda, fit->lambda + q * q, lambda_.data().begin());
  coefficients_.assign(fit->coefficients, fit->coefficients + p);
  random_effects_.assign(groups, std::vector<double>(q, 0.0));
  for (std::size_t g = 0; g < groups; ++g)
    std::copy(fit->random_effects + g * q, fit->random_effects + (g + 1) * q,
              random_effects_[g].begin());
  linear_predictors_.assign(fit->linear_predictors, fit->linear_predictors + n);
  fitted_.assign(fit->fitted, fit->fitted + n);
  fixed_effect_covariance_ = DenseMatrix<double>(p, p, 0.0);
  std::copy(fit->fixed_effect_covariance, fit->fixed_effect_covariance + p * p,
            fixed_effect_covariance_.data().begin());
  standard_errors_.assign(fit->standard_errors, fit->standard_errors + p);
  z_values_.assign(fit->z_values, fit->z_values + p);
  p_values_.assign(fit->p_values, fit->p_values + p);
  random_effect_covariance_ = DenseMatrix<double>(q, q, 0.0);
  std::copy(fit->random_effect_covariance, fit->random_effect_covariance + q * q,
            random_effect_covariance_.data().begin());

  beta_path_.assign(states, {});
  effects_path_.assign(states, {});
  theta_path_.assign(states, {});
  for (std::size_t s = 0; s < states; ++s) {
    beta_path_[s].assign(fit->beta_path + s * p, fit->beta_path + (s + 1) * p);
    const double* effects = fit->effects_path + s * groups * q;
    effects_path_[s].assign(groups, std::vector<double>(q, 0.0));
    for (std::size_t g = 0; g < groups; ++g)
      std::copy(effects + g * q, effects + (g + 1) * q, effects_path_[s][g].begin());
    theta_path_[s].assign(fit->theta_path + s * n_theta, fit->theta_path + (s + 1) * n_theta);
  }
  change_path_.assign(fit->change_path, fit->change_path + fit->iterations);
  criterion_path_.assign(fit->criterion_path, fit->criterion_path + fit->iterations);
}

std::vector<double> GLMM::random_effect_std_devs() const {
  std::vector<double> sd(random_effect_covariance_.rows());
  datamunge_stats_glmm_random_effect_std_devs(cmat(random_effect_covariance_), sd.data());
  return sd;
}

double GLMM::random_effect_correlation(const std::size_t i, const std::size_t j) const {
  double out = 0.0;
  base::check(
      datamunge_stats_glmm_random_effect_correlation(cmat(random_effect_covariance_), i, j, &out));
  return out;
}

double GLMM::aic() const {
  return datamunge_stats_glmm_aic(deviance_, coefficients_.size(), random_effect_names_.size(),
                                  options_.fixed_random_intercept_sd ? 1 : 0);
}

double GLMM::bic() const {
  return datamunge_stats_glmm_bic(deviance_, coefficients_.size(), random_effect_names_.size(),
                                  options_.fixed_random_intercept_sd ? 1 : 0, observations_);
}

std::string GLMM::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void GLMM::print_summary() const {
  print_summary(std::cout);
}

void GLMM::print_summary(std::ostream& os) const {
  const std::size_t q = random_effect_names_.size();
  os << "Generalized linear mixed model fit by PQL (" << family() << ", "
     << (options_.family == GLMMFamily::Binomial ? "logit" : "log") << " link)\n";
  os << "Formula: " << formula_text_ << "\n\n";

  os << "Working-Gaussian quantities (not marginal GLMM likelihood criteria):\n";
  os << "  working AIC  working BIC  working criterion\n";
  os << std::fixed << std::setprecision(1);
  os << ' ' << std::setw(8) << aic() << ' ' << std::setw(8) << bic() << ' ' << std::setw(8)
     << deviance_ << "\n\n";

  const auto sd = random_effect_std_devs();
  os << "Random effects:\n";
  os << ' ' << std::left << std::setw(9) << "Groups" << std::setw(13) << "Name" << std::right
     << std::setw(10) << "Variance" << std::setw(10) << "Std.Dev." << std::setw(7) << "Corr"
     << "\n";
  os << std::setprecision(4);
  for (std::size_t i = 0; i < q; ++i) {
    os << ' ' << std::left << std::setw(9) << (i == 0 ? group_variable_ : std::string())
       << std::setw(13) << random_effect_names_[i] << std::right << std::setw(10)
       << random_effect_covariance_(i, i) << std::setw(10) << sd[i];
    for (std::size_t j = 0; j < i; ++j)
      os << std::setw(7) << random_effect_correlation(i, j);
    os << "\n";
  }
  os << "Number of obs: " << observations_ << ", groups: " << group_variable_ << ", "
     << group_labels_.size() << "\n";
  os << "PQL outer iterations used: " << iterations_used_
     << "; converged: " << (converged_ ? "yes" : "no") << "\n";
  os << "Covariance at boundary: " << (covariance_at_boundary_ ? "yes" : "no") << "\n\n";

  os << "Fixed effects:\n";
  os << std::left << std::setw(16) << "" << std::right << std::setw(12) << "Estimate"
     << std::setw(12) << "Std.Error" << std::setw(10) << "z value" << std::setw(12) << "Pr(>|z|)"
     << "\n";
  for (std::size_t j = 0; j < coefficients_.size(); ++j) {
    os << std::left << std::setw(16) << design_.coefficient_names[j] << std::right << std::setw(12)
       << coefficients_[j] << std::setw(12) << standard_errors_[j] << std::setw(10) << z_values_[j]
       << std::setw(12) << p_values_[j] << "\n";
  }
}

std::vector<double> GLMM::predict_fixed(const dstruct::DataFrame& newdata) const {
  design_.validate_categorical_levels(newdata, "GLMM::predict_fixed");
  const auto          raw = design_.build_matrix(newdata, false);
  std::vector<double> out(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
  for (std::size_t i = 0; i < raw.X.rows(); ++i) {
    double eta = 0.0;
    for (std::size_t j = 0; j < rank(); ++j) {
      if (!std::isfinite(raw.X(i, j)))
        throw std::invalid_argument("GLMM: query predictors must be finite");
      eta += raw.X(i, j) * coefficients_[j];
    }
    if (!std::isfinite(eta))
      throw std::invalid_argument("GLMM: query linear predictor overflow");
    const double mu = inverse_link(options_.family, eta);
    if (!std::isfinite(mu))
      throw std::invalid_argument("GLMM: query mean overflow");
    out[raw.used_row_indices[i]] = mu;
  }
  return out;
}

dstruct::DataFrame GLMM::prediction_frame(const dstruct::DataFrame& newdata) const {
  const auto                                   fixed = predict_fixed(newdata);
  auto                                         fit   = fixed;
  std::vector<std::string>                     status(newdata.nrows(), "incomplete");
  std::unordered_map<std::string, std::size_t> lookup;
  for (std::size_t g = 0; g < num_groups(); ++g)
    lookup.emplace(group_labels_[g], g);
  // Use the design predictor, not a forward link of the possibly saturated mean.
  const auto raw = design_.build_matrix(newdata, false);
  for (std::size_t i = 0; i < raw.X.rows(); ++i) {
    const auto row = raw.used_row_indices[i];
    status[row]    = "missing";
    if (!newdata.has_column(group_variable_) || newdata.is_null(group_variable_, row))
      continue;
    const bool numeric =
        newdata.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric;
    if (numeric != group_is_numeric_)
      throw std::invalid_argument("GLMM: query grouping column type differs from training");
    const auto it = lookup.find(group_key(newdata, group_variable_, row));
    if (it == lookup.end()) {
      status[row] = "unseen";
      continue;
    }
    status[row] = "known";
    double eta  = 0.0;
    for (std::size_t j = 0; j < rank(); ++j)
      eta += raw.X(i, j) * coefficients_[j];
    const auto& b = random_effects_[it->second];
    std::size_t k = 0;
    if (random_intercept_)
      eta += b[k++];
    bool complete = true;
    for (const auto& v : random_slope_vars_) {
      if (!newdata.has_column(v))
        throw std::invalid_argument("GLMM: query missing random slope " + v);
      if (newdata.is_null(v, row)) {
        complete = false;
        break;
      }
      const double x = newdata.double_at(v, row);
      if (!std::isfinite(x))
        throw std::invalid_argument("GLMM: query random slopes must be finite");
      eta += x * b[k++];
    }
    if (!complete) {
      fit[row]    = std::numeric_limits<double>::quiet_NaN();
      status[row] = "incomplete";
      continue;
    }
    if (!std::isfinite(eta))
      throw std::invalid_argument("GLMM: query linear predictor overflow");
    fit[row] = inverse_link(options_.family, eta);
    if (!std::isfinite(fit[row]))
      throw std::invalid_argument("GLMM: query mean overflow");
  }
  dstruct::DataFrame out;
  out.add_column("fit", fit);
  out.add_column("fixed_fit", fixed);
  out.add_column("group_status", status);
  return out;
}

std::vector<double> GLMM::predict(const dstruct::DataFrame& newdata) const {
  return prediction_frame(newdata).numeric_column("fit").values();
}

dstruct::DataFrame GLMM::coefficient_frame() const {
  dstruct::DataFrame out;
  out.add_column("term", coefficient_names());
  out.add_column("estimate", coefficients_);
  out.add_column("std_error", standard_errors_);
  out.add_column("z_value", z_values_);
  out.add_column("p_value", p_values_);
  return out;
}

dstruct::DataFrame GLMM::random_effects_frame() const {
  dstruct::DataFrame out;
  out.add_column("group", group_labels_);
  std::vector<double> n(num_groups());
  for (std::size_t g = 0; g < num_groups(); ++g)
    n[g] = static_cast<double>(group_rows_[g].size());
  out.add_column("n", n);
  for (std::size_t k = 0; k < random_effect_names_.size(); ++k) {
    std::vector<double> column(num_groups());
    for (std::size_t g = 0; g < num_groups(); ++g)
      column[g] = random_effects_[g][k];
    out.add_column(random_effect_names_[k], column);
  }
  return out;
}

dstruct::DataFrame GLMM::working_data(std::size_t iteration) const {
  const bool          in_range = iteration < iterations_used_;
  const auto          effects  = in_range ? flatten(effects_path_[iteration]) : std::vector<double>{};
  std::vector<double> row(observations_), eta(observations_), mu(observations_),
      weight(observations_), z(observations_);
  std::vector<std::string> group(observations_);
  const auto data = glmm_data(design_matrix_, response_, random_effect_design_, group_index_,
                              group_labels_.size(), options_.family, design_.has_intercept);
  base::check(datamunge_stats_glmm_working_data(
      &data, in_range ? beta_path_[iteration].data() : nullptr, in_range ? effects.data() : nullptr,
      iteration, iterations_used_, eta.data(), mu.data(), weight.data(), z.data()));
  for (std::size_t i = 0; i < observations_; ++i) {
    row[i]   = static_cast<double>(fitted_rows_[i]);
    group[i] = group_labels_[group_index_[i]];
  }
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("group", group);
  out.add_column("response", response_);
  out.add_column("eta", eta);
  out.add_column("mu", mu);
  out.add_column("weight", weight);
  out.add_column("z", z);
  return out;
}

dstruct::DataFrame GLMM::iteration_history() const {
  dstruct::DataFrame  out;
  std::vector<double> index(iterations_used_);
  for (std::size_t i = 0; i < iterations_used_; ++i)
    index[i] = static_cast<double>(i + 1);
  out.add_column("iteration", index);
  out.add_column("max_relative_change", change_path_);
  out.add_column("working_criterion", criterion_path_);
  for (std::size_t j = 0; j < rank(); ++j) {
    std::vector<double> column(iterations_used_);
    for (std::size_t i = 0; i < iterations_used_; ++i)
      column[i] = beta_path_[i + 1][j];
    out.add_column("beta:" + coefficient_names()[j], column);
  }
  const std::size_t                q = random_effect_names_.size();
  std::vector<std::vector<double>> sds(iterations_used_, std::vector<double>(q));
  for (std::size_t i = 0; i < iterations_used_; ++i)
    datamunge_stats_glmm_theta_std_devs(theta_path_[i + 1].data(), q, sds[i].data());
  for (std::size_t k = 0; k < q; ++k) {
    std::vector<double> column(iterations_used_);
    for (std::size_t i = 0; i < iterations_used_; ++i)
      column[i] = sds[i][k];
    out.add_column("sd:" + random_effect_names_[k], column);
  }
  return out;
}

double GLMM::working_criterion_at(const std::vector<double>& theta, std::size_t iteration) const {
  const bool in_range = iteration < iterations_used_;
  const auto effects  = in_range ? flatten(effects_path_[iteration]) : std::vector<double>{};
  const auto data     = glmm_data(design_matrix_, response_, random_effect_design_, group_index_,
                                  group_labels_.size(), options_.family, design_.has_intercept);
  double     out      = 0.0;
  base::check(datamunge_stats_glmm_working_criterion_at(
      &data, in_range ? beta_path_[iteration].data() : nullptr, in_range ? effects.data() : nullptr,
      iteration, iterations_used_, theta.data(), theta.size(), &out));
  return out;
}

dstruct::DataFrame GLMM::binomial_score(const dstruct::DataFrame& data, double threshold) const {
  if (options_.family != GLMMFamily::Binomial || !(threshold > 0 && threshold < 1) ||
      !std::isfinite(threshold))
    throw std::invalid_argument(
        "GLMM::binomial_score: binary model and threshold in (0,1) required");
  const auto raw         = design_.build_matrix(data, true);
  const auto predictions = predict(data.take_rows(raw.used_row_indices));
  double     n = 0, correct = 0, brier = 0, loss = 0;
  for (std::size_t i = 0; i < raw.y.size(); ++i) {
    const double p = predictions[i], y = raw.y[i];
    if (std::isnan(p))
      continue;
    base::check(datamunge_stats_glmm_validate_response(DATAMUNGE_STATS_GLMM_BINOMIAL, &y, 1));
    const double probability = std::clamp(
        p, std::numeric_limits<double>::epsilon(), 1.0 - std::numeric_limits<double>::epsilon());
    n += 1;
    correct += static_cast<double>((p >= threshold) == (y == 1));
    brier += (p - y) * (p - y);
    loss -= y * std::log(probability) + (1 - y) * std::log1p(-probability);
  }
  if (n == 0)
    throw std::runtime_error("GLMM::binomial_score: no complete scoring rows");
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{n});
  out.add_column("accuracy", std::vector<double>{correct / n});
  out.add_column("brier", std::vector<double>{brier / n});
  out.add_column("log_loss", std::vector<double>{loss / n});
  return out;
}

dstruct::DataFrame GLMM::training_details() const {
  std::vector<double>      row(observations_), fixed(observations_), residual(observations_);
  std::vector<std::string> group(observations_);
  for (std::size_t i = 0; i < observations_; ++i) {
    row[i]   = static_cast<double>(fitted_rows_[i]);
    group[i] = group_labels_[group_index_[i]];
  }
  const auto data = glmm_data(design_matrix_, response_, random_effect_design_, group_index_,
                              group_labels_.size(), options_.family, design_.has_intercept);
  datamunge_stats_glmm_training_details(&data, coefficients_.data(), fitted_.data(), fixed.data(),
                                        residual.data());
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("group", group);
  out.add_column("response", response_);
  out.add_column("fitted", fitted_);
  out.add_column("fixed_fit", fixed);
  out.add_column("eta", linear_predictors_);
  out.add_column("pearson_residual", residual);
  return out;
}

dstruct::DataFrame GLMM::model_summary() const {
  dstruct::DataFrame out;
  out.add_column("family", std::vector<std::string>{family()});
  out.add_column("n", std::vector<double>{static_cast<double>(observations_)});
  out.add_column("groups", std::vector<double>{static_cast<double>(num_groups())});
  out.add_column("p", std::vector<double>{static_cast<double>(rank())});
  out.add_column("q", std::vector<double>{static_cast<double>(random_effect_names_.size())});
  out.add_column("iterations", std::vector<double>{static_cast<double>(iterations_used_)});
  out.add_column("converged", std::vector<std::string>{converged_ ? "yes" : "no"});
  out.add_column(
      "covariance_boundary", std::vector<std::string>{covariance_at_boundary_ ? "yes" : "no"});
  out.add_column("working_criterion", std::vector<double>{deviance_});
  return out;
}

dstruct::DataFrame simulate_glmm_random_intercepts(
    GLMMFamily    family,
    std::size_t   groups,
    std::size_t   observations_per_group,
    double        intercept,
    double        slope,
    double        random_intercept_sd,
    std::uint64_t seed) {
  datamunge_stats_GLMMSimulation sim{};
  base::check(datamunge_stats_glmm_simulate_random_intercepts(c_family(family), groups,
                                                              observations_per_group, intercept,
                                                              slope, random_intercept_sd, seed, &sim));
  const std::unique_ptr<datamunge_stats_GLMMSimulation,
                        decltype([](datamunge_stats_GLMMSimulation* s) {
                          datamunge_stats_GLMMSimulation_free(s);
                        })>
                           owner(&sim);
  const std::size_t        n = sim.n;
  std::vector<std::string> labels;
  labels.reserve(n);
  for (std::size_t g = 0; g < groups; ++g)
    for (std::size_t j = 0; j < observations_per_group; ++j)
      labels.push_back("g" + std::to_string(g + 1));
  dstruct::DataFrame out;
  out.add_column("group", labels);
  out.add_column("x", std::vector<double>(sim.x, sim.x + n));
  out.add_column("y", std::vector<double>(sim.y, sim.y + n));
  out.add_column("true_effect", std::vector<double>(sim.true_effect, sim.true_effect + n));
  out.add_column("true_mean", std::vector<double>(sim.true_mean, sim.true_mean + n));
  return out;
}

} // namespace datamunge::stats
