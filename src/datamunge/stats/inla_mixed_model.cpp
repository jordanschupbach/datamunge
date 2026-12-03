/// @file inla_mixed_model.cpp
/// @brief Formula-driven Gaussian-strategy INLA with bounded proper factor-scale priors.
#include <algorithm>
#include <cmath>
#include <datamunge/bayes/inla_diagnostics.hpp>
#include <datamunge/stats/detail/mixed_model_formula.hpp>
#include <datamunge/stats/inla_mixed_model.h>
#include <datamunge/stats/inla_mixed_model.hpp>
#include <datamunge/base/bridge.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace datamunge::stats {

/// @brief Conversions between the C core (inla_mixed_model.h) and the C++ model.
namespace {

/// @brief Reused linalg DenseMatrix primitive.
using linalg::DenseMatrix;

/// @brief Reused detail find_random_effect_span primitive.
using detail::find_random_effect_span;
/// @brief Reused detail mixed_model_trim primitive.
using detail::mixed_model_trim;
/// @brief Reused detail parse_random_effect_rhs primitive.
using detail::parse_random_effect_rhs;
/// @brief Reused detail RandomEffectSpec primitive.
using detail::RandomEffectSpec;

/// @brief The C controls matching @p o.
/// @param o C++ controls.
/// @return The same controls as a C struct.
datamunge_stats_INLAMixedModelOptions to_c(const INLAMixedModelOptions& o) noexcept {
  datamunge_stats_INLAMixedModelOptions c;
  c.family                  = static_cast<int>(o.family);
  c.strategy                = static_cast<int>(o.strategy);
  c.fixed_effect_prior_sd   = o.fixed_effect_prior_sd;
  c.lambda_diag_epsilon     = o.lambda_diag_epsilon;
  c.lambda_bound            = o.lambda_bound;
  c.log_sigma_search_radius = o.log_sigma_search_radius;
  c.grid_points_per_dim     = o.grid_points_per_dim;
  c.grid_span               = o.grid_span;
  c.mode_population_size    = o.mode_population_size;
  c.mode_max_generations    = o.mode_max_generations;
  c.seed                    = o.seed;
  return c;
}

/// @brief Read-only C view of a row-major DenseMatrix.
/// @param m The matrix.
/// @return The view.
datamunge_cmat_f64 cview(const DenseMatrix<double>& m) noexcept {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Frees a C INLA result on scope exit.
struct ResultGuard {
  datamunge_bayes_INLAResult* r; ///< Borrowed result.
  ~ResultGuard() { datamunge_bayes_INLAResult_free(r); }
};

/// @brief Copies a C INLA result into the C++ result type (as bayes::INLA::fit() does).
/// @param r The C result.
/// @return The same values in owned C++ containers.
bayes::INLAResult to_cpp(const datamunge_bayes_INLAResult& r) {
  const std::size_t p = r.latent_dim, d = r.theta_dim, K = r.grid_size;
  bayes::INLAResult out;
  out.latent_mean.assign(r.latent_mean, r.latent_mean + p);
  out.latent_sd.assign(r.latent_sd, r.latent_sd + p);
  out.theta_mean.assign(r.theta_mean, r.theta_mean + d);
  out.theta_sd.assign(r.theta_sd, r.theta_sd + d);
  out.log_marginal_likelihood = r.log_marginal_likelihood;
  out.theta_dim               = d;
  out.theta_grid.assign(r.theta_grid, r.theta_grid + K * d);
  out.theta_grid_weights.assign(r.theta_grid_weights, r.theta_grid_weights + K);
  out.theta_mode.assign(r.theta_mode, r.theta_mode + d);
  out.log_posterior_at_mode = r.log_posterior_at_mode;
  out.theta_log_posterior.assign(r.theta_log_posterior, r.theta_log_posterior + K);
  out.conditional_means.reserve(K);
  out.conditional_covariances.reserve(K);
  for (std::size_t k = 0; k < K; ++k) {
    out.conditional_means.emplace_back(r.conditional_means + k * p, r.conditional_means + (k + 1) * p);
    out.conditional_covariances.emplace_back(
        p, p,
        std::vector<double>(r.conditional_covariances + k * p * p,
                            r.conditional_covariances + (k + 1) * p * p));
  }
  out.conditional_iterations.assign(r.conditional_iterations, r.conditional_iterations + K);
  out.conditional_gradient_inf.assign(r.conditional_gradient_inf, r.conditional_gradient_inf + K);
  out.latent_covariance =
      DenseMatrix<double>(p, p, std::vector<double>(r.latent_covariance, r.latent_covariance + p * p));
  out.latent_within_variance.assign(r.latent_within_variance, r.latent_within_variance + p);
  out.latent_between_variance.assign(r.latent_between_variance, r.latent_between_variance + p);
  out.grid_cell_volume = r.grid_cell_volume;
  out.theta_grid_cell_volumes.assign(r.theta_grid_cell_volumes, r.theta_grid_cell_volumes + K);
  out.grid_covariance_fallback = r.grid_covariance_fallback != 0;
  out.grid_edge_mass           = r.grid_edge_mass;
  out.grid_requested_points    = r.grid_requested_points;
  out.grid_skipped_points      = r.grid_skipped_points;
  return out;
}

} // namespace

INLAMixedModel::INLAMixedModel(
    const dstruct::DataFrame& data,
    const std::string&        formula,
    INLAMixedModelOptions     options)
    : formula_text_(formula), fixed_formula_("y ~ 1"), options_(options) {
  const auto c_options = to_c(options_);
  base::check(datamunge_stats_INLAMixedModelOptions_validate(&c_options));
  fit(data);
}

std::string INLAMixedModel::family() const {
  switch (options_.family) {
    case INLAMixedModelFamily::Gaussian:
      return "gaussian";
    case INLAMixedModelFamily::Binomial:
      return "binomial";
    case INLAMixedModelFamily::Poisson:
      return "poisson";
  }
  return "unknown";
}

void INLAMixedModel::fit(const dstruct::DataFrame& data) {
  const auto span = find_random_effect_span(formula_text_);
  if (!span.has_value())
    throw std::invalid_argument(
        "INLAMixedModel: formula must contain exactly one random-effects term '(... | group)'");
  const std::size_t pipe_pos = span->content.find('|');
  if (pipe_pos == std::string::npos)
    throw std::invalid_argument("INLAMixedModel: random-effects term must contain '|'");
  const std::string random_rhs = mixed_model_trim(span->content.substr(0, pipe_pos));
  group_variable_              = mixed_model_trim(span->content.substr(pipe_pos + 1));
  if (group_variable_.empty())
    throw std::invalid_argument("INLAMixedModel: missing grouping variable after '|'");

  const RandomEffectSpec spec = parse_random_effect_rhs(random_rhs);
  random_intercept_           = spec.intercept;
  random_slope_vars_          = spec.slope_vars;
  if (!random_intercept_ && random_slope_vars_.empty())
    throw std::invalid_argument(
        "INLAMixedModel: random-effects term has no terms (no intercept, no slopes)");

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
    throw std::invalid_argument(
        "INLAMixedModel: grouping column '" + group_variable_ + "' not found");
  for (const auto& v : random_slope_vars_) {
    if (!data.has_column(v))
      throw std::invalid_argument("INLAMixedModel: random-slope column '" + v + "' not found");
    if (data.column_type(v) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument(
          "INLAMixedModel: random-slope column '" + v + "' must be numeric");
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
  if (n <= p)
    throw std::invalid_argument(
        "INLAMixedModel: not enough complete observations to fit the fixed effects");

  DenseMatrix<double> X(n, p, 0.0);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < p; ++j)
      X(i, j) = design_data.X(final_positions[i], j);
    y[i] = design_data.y[final_positions[i]];
  }
  base::check(datamunge_stats_inla_mixed_model_validate_response(static_cast<int>(options_.family), y.data(), y.size()));

  const std::size_t q = (random_intercept_ ? 1 : 0) + random_slope_vars_.size();
  random_effect_names_.clear();
  if (random_intercept_)
    random_effect_names_.emplace_back("(Intercept)");
  for (const auto& v : random_slope_vars_)
    random_effect_names_.push_back(v);

  const bool group_is_numeric =
      data.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric;
  group_is_numeric_ = group_is_numeric;
  std::vector<double> Z(n * q, 0.0); // row-major n x q
  group_index_.assign(n, 0);
  group_labels_.clear();
  std::unordered_map<std::string, std::size_t> group_lookup;

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t row = final_rows[i];
    std::string       key;
    if (group_is_numeric) {
      std::ostringstream oss;
      const double       value = data.double_at(group_variable_, row);
      if (!std::isfinite(value))
        throw std::invalid_argument("INLAMixedModel: nonfinite group");
      oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
      key = oss.str();
    } else {
      key = data.string_at(group_variable_, row);
    }
    const auto  it = group_lookup.find(key);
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
    if (random_intercept_)
      Z[i * q + col++] = 1.0;
    for (const auto& v : random_slope_vars_)
      Z[i * q + col++] = data.double_at(v, row);
  }

  if (group_labels_.size() < 2)
    throw std::invalid_argument(
        "INLAMixedModel: grouping factor '" + group_variable_ +
        "' must have at least 2 distinct levels");

  group_rows_.assign(group_labels_.size(), {});
  for (std::size_t i = 0; i < n; ++i)
    group_rows_[group_index_[i]].push_back(i);

  observations_                = n;
  const std::size_t num_groups = group_labels_.size();
  const std::size_t q_total    = q * num_groups;
  const std::size_t n_latent   = p + q_total;

  // Latent-field design D = [X | block-placed Z], priors, precision and the INLA fit run in C.
  DenseMatrix<double>     D(n, n_latent, 0.0);
  const auto              c_options = to_c(options_);
  const datamunge_cmat_f64 z_view{Z.data(), n, q, static_cast<std::ptrdiff_t>(q), 1};
  const datamunge_mat_f64  d_view{D.data().data(), n, n_latent, static_cast<std::ptrdiff_t>(n_latent), 1};
  lambda_free_count_ = datamunge_stats_inla_mixed_model_lambda_count(q);
  datamunge_bayes_INLAResult c_result{};
  const ResultGuard          free_result{&c_result};
  base::check(datamunge_stats_inla_mixed_model_fit(&c_options, cview(X), y.data(), z_view, group_index_.data(),
                                                   num_groups, d_view, &c_result));
  posterior_ = to_cpp(c_result);
  const auto& result = posterior_;
  used_rows_         = final_rows;
  latent_design_     = D;
  response_          = y;

  fixed_effects_mean_.assign(
      result.latent_mean.begin(), result.latent_mean.begin() + static_cast<long>(p));
  fixed_effects_sd_.assign(
      result.latent_sd.begin(), result.latent_sd.begin() + static_cast<long>(p));

  random_effects_mean_.assign(num_groups, std::vector<double>(q, 0.0));
  random_effects_sd_.assign(num_groups, std::vector<double>(q, 0.0));
  for (std::size_t g = 0; g < num_groups; ++g) {
    for (std::size_t k = 0; k < q; ++k) {
      random_effects_mean_[g][k] = result.latent_mean[p + g * q + k];
      random_effects_sd_[g][k]   = result.latent_sd[p + g * q + k];
    }
  }

  theta_mean_              = result.theta_mean;
  log_marginal_likelihood_ = result.log_marginal_likelihood;
}

std::vector<double> INLAMixedModel::random_effect_std_devs() const {
  std::vector<double> sd(random_effect_names_.size());
  base::check(datamunge_stats_inla_mixed_model_std_devs(theta_mean_.data(), theta_mean_.size(), sd.size(),
                                                        sd.data()));
  return sd;
}

double INLAMixedModel::residual_std_dev() const {
  double sd = 0;
  base::check(datamunge_stats_inla_mixed_model_residual_std_dev(static_cast<int>(options_.family),
                                                                theta_mean_.data(), theta_mean_.size(),
                                                                random_effect_names_.size(), &sd));
  return sd;
}

std::string INLAMixedModel::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void INLAMixedModel::print_summary() const {
  print_summary(std::cout);
}

void INLAMixedModel::print_summary(std::ostream& os) const {
  os << "Generalized linear mixed model: Gaussian-strategy INLA (" << family() << ")\n";
  os << "Formula: " << formula_text_ << "\n\n";

  os << "log marginal likelihood: " << log_marginal_likelihood_ << "\n\n";

  const auto sd = random_effect_std_devs();
  os << "Random-effect SDs evaluated at posterior mean theta:\n";
  os << ' ' << std::left << std::setw(9) << "Groups" << std::setw(13) << "Name" << std::right
     << std::setw(10) << "Std.Dev."
     << "\n";
  os << std::fixed << std::setprecision(4);
  for (std::size_t i = 0; i < sd.size(); ++i) {
    os << ' ' << std::left << std::setw(9) << (i == 0 ? group_variable_ : std::string())
       << std::setw(13) << random_effect_names_[i] << std::right << std::setw(10) << sd[i] << "\n";
  }
  if (options_.family == INLAMixedModelFamily::Gaussian)
    os << "Residual Std.Dev.: " << residual_std_dev() << "\n";
  os << "Number of obs: " << observations_ << ", groups: " << group_variable_ << ", "
     << group_labels_.size() << "\n\n";

  os << "Fixed effects (posterior mean +/- posterior sd):\n";
  os << std::left << std::setw(16) << "" << std::right << std::setw(12) << "Mean" << std::setw(12)
     << "SD" << "\n";
  for (std::size_t j = 0; j < fixed_effects_mean_.size(); ++j) {
    os << std::left << std::setw(16) << design_.coefficient_names[j] << std::right << std::setw(12)
       << fixed_effects_mean_[j] << std::setw(12) << fixed_effects_sd_[j] << "\n";
  }
}

std::vector<double> INLAMixedModel::predict(const dstruct::DataFrame& newdata) const {
  design_.validate_categorical_levels(newdata, "INLAMixedModel::predict");

  std::unordered_map<std::string, std::size_t> group_lookup;
  for (std::size_t g = 0; g < group_labels_.size(); ++g)
    group_lookup.emplace(group_labels_[g], g);

  const bool group_is_numeric = group_is_numeric_;
  if (newdata.has_column(group_variable_) &&
      ((newdata.column_type(group_variable_) == dstruct::DataFrame::ColumnType::Numeric) !=
       group_is_numeric_))
    throw std::invalid_argument("INLAMixedModel::predict: group storage type differs from fit");
  for (const auto& v : random_slope_vars_)
    if (!newdata.has_column(v) || newdata.column_type(v) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("INLAMixedModel::predict: numeric random slope required");

  std::vector<double> preds(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
  for (std::size_t row = 0; row < newdata.nrows(); ++row) {
    bool valid = true;
    for (const auto& v : random_slope_vars_)
      valid &= !newdata.is_null(v, row) && std::isfinite(newdata.double_at(v, row));
    std::size_t column = 0;
    double      eta    = design_.has_intercept ? fixed_effects_mean_[column++] : 0;
    for (const auto& term : design_.columns) {
      double value = 0;
      if (!term.evaluate(newdata, row, value) || !std::isfinite(value)) {
        valid = false;
        break;
      }
      eta += value * fixed_effects_mean_[column++];
    }
    if (!valid)
      continue;

    if (newdata.has_column(group_variable_) && !newdata.is_null(group_variable_, row)) {
      std::string key;
      if (group_is_numeric) {
        std::ostringstream oss;
        const double       value = newdata.double_at(group_variable_, row);
        if (!std::isfinite(value))
          throw std::invalid_argument("INLAMixedModel::predict: nonfinite group");
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        key = oss.str();
      } else {
        key = newdata.string_at(group_variable_, row);
      }
      const auto it = group_lookup.find(key);
      if (it != group_lookup.end()) {
        const auto& bg  = random_effects_mean_[it->second];
        std::size_t col = 0;
        if (random_intercept_)
          eta += bg[col++];
        for (const auto& v : random_slope_vars_) {
          if (newdata.has_column(v) && !newdata.is_null(v, row))
            eta += newdata.double_at(v, row) * bg[col];
          ++col;
        }
      }
    }
    preds[row] = datamunge_stats_inla_mixed_model_inverse_link(static_cast<int>(options_.family), eta);
  }
  return preds;
}

dstruct::DataFrame INLAMixedModel::fixed_effects_frame() const {
  const auto         p = fixed_effects_mean_.size();
  dstruct::DataFrame out;
  out.add_column("term", design_.coefficient_names);
  out.add_column("mean", fixed_effects_mean_);
  out.add_column("sd", fixed_effects_sd_);
  out.add_column(
      "within_variance",
      std::vector<double>(
          posterior_.latent_within_variance.begin(),
          posterior_.latent_within_variance.begin() + p));
  out.add_column(
      "between_variance",
      std::vector<double>(
          posterior_.latent_between_variance.begin(),
          posterior_.latent_between_variance.begin() + p));
  return out;
}
dstruct::DataFrame INLAMixedModel::random_effects_frame() const {
  const auto               p = fixed_effects_mean_.size(), q = random_effect_names_.size();
  std::vector<std::string> group, term;
  std::vector<double>      mean, sd, within, between, lower, upper;
  for (std::size_t g = 0; g < num_groups(); ++g)
    for (std::size_t j = 0; j < q; ++j) {
      const auto index = p + g * q + j;
      group.push_back(group_labels_[g]);
      term.push_back(random_effect_names_[j]);
      lower.push_back(bayes::inla_latent_quantile(posterior_, index, .025));
      upper.push_back(bayes::inla_latent_quantile(posterior_, index, .975));
      mean.push_back(random_effects_mean_[g][j]);
      sd.push_back(random_effects_sd_[g][j]);
      within.push_back(posterior_.latent_within_variance[index]);
      between.push_back(posterior_.latent_between_variance[index]);
    }
  dstruct::DataFrame out;
  out.add_column("group", group);
  out.add_column("term", term);
  out.add_column("mean", mean);
  out.add_column("sd", sd);
  out.add_column("within_variance", within);
  out.add_column("between_variance", between);
  out.add_column("q025", lower);
  out.add_column("q975", upper);
  return out;
}
dstruct::DataFrame INLAMixedModel::variance_components_frame() const {
  const auto q    = random_effect_names_.size(),
             dims = q + (options_.family == INLAMixedModelFamily::Gaussian ? 1 : 0),
             k    = posterior_.theta_grid_weights.size();
  std::vector<double> mean(dims, 0), sd(dims, 0);
  base::check(datamunge_stats_inla_mixed_model_variance_components(
      posterior_.theta_grid.data(), posterior_.theta_grid_weights.data(), k, posterior_.theta_dim, q, dims > q ? 1 : 0,
      mean.data(), sd.data()));
  auto names   = random_effect_names_;
  auto at_mean = random_effect_std_devs();
  if (dims > q) {
    names.push_back("residual");
    at_mean.push_back(residual_std_dev());
  }
  dstruct::DataFrame out;
  out.add_column("component", names);
  out.add_column("mean_sd", mean);
  out.add_column("sd_of_sd", sd);
  out.add_column("sd_at_mean_theta", at_mean);
  return out;
}

} // namespace datamunge::stats
