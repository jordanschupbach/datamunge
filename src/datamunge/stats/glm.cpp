/// @file glm.cpp
/// @brief IRLS, grouped binomial fitting, finite-domain guards and GLM diagnostic tables.
#include <algorithm>
#include <cmath>
#include <datamunge/linalg/qr.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/glm.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "glm_family.hpp"

namespace datamunge::stats {

/// @brief Internal GLM family arithmetic, validation and text formatting.
namespace {

/// @brief Circle constant used in the Gaussian likelihood.
constexpr double kPi = 3.14159265358979323846;

/// @brief Scatters compact retained-row values into a query-sized NaN vector.
/// @param used_rows Original retained indices.
/// @param total_rows Requested output length.
/// @param compact Values aligned to used_rows.
/// @return Owned aligned vector.
std::vector<double> expand_to_full(
    const std::vector<std::size_t>& used_rows,
    std::size_t                     total_rows,
    const std::vector<double>&      compact) {
  std::vector<double> out(total_rows, std::numeric_limits<double>::quiet_NaN());
  for (std::size_t i = 0; i < used_rows.size(); ++i)
    out[used_rows[i]] = compact[i];
  return out;
}

/// @brief R type-7 quantile of a nonempty sorted vector.
/// @param sorted Sorted nonempty values.
/// @param p Probability in [0,1].
/// @return Linearly interpolated quantile.
double quantile_type7(const std::vector<double>& sorted, double p) {
  if (sorted.size() == 1)
    return sorted.front();
  const double      n  = static_cast<double>(sorted.size());
  const double      h  = (n - 1.0) * p;
  const std::size_t lo = static_cast<std::size_t>(std::floor(h));
  const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (h - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

/// @brief Formats a statistic with fixed or scientific precision.
/// @param v Numeric statistic.
/// @param precision Fixed decimal precision.
/// @return Owned text.
std::string format_stat(double v, int precision = 5) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v > 0 ? "Inf" : "-Inf";
  std::ostringstream oss;
  const double       mag = std::fabs(v);
  if (v != 0.0 && (mag >= 1e6 || mag < 1e-4)) {
    oss << std::scientific << std::setprecision(3) << v;
  } else {
    oss << std::fixed << std::setprecision(precision) << v;
  }
  return oss.str();
}

/// @brief Formats small p-values scientifically.
/// @param p Reference probability.
/// @return Owned text.
std::string format_pvalue(double p) {
  std::ostringstream oss;
  if (p < 1e-4) {
    oss << std::scientific << std::setprecision(3) << p;
  } else {
    oss << std::fixed << std::setprecision(4) << p;
  }
  return oss.str();
}

/// @brief R-style significance code.
/// @param p Reference probability.
/// @return Owned code.
std::string significance_stars(double p) {
  if (p < 0.001)
    return "***";
  if (p < 0.01)
    return "**";
  if (p < 0.05)
    return "*";
  if (p < 0.1)
    return ".";
  return "";
}

/// @brief Printable R family name.
/// @param f Response family.
/// @return Static family-name string.
const char* family_name(GLMFamily f) {
  switch (f) {
    case GLMFamily::Gaussian:
      return "gaussian";
    case GLMFamily::Binomial:
      return "binomial";
    case GLMFamily::Poisson:
      return "poisson";
    case GLMFamily::Gamma:
      return "Gamma";
  }
  return "unknown";
}

/// @brief Printable name of the selected link.
/// @param f Response family.
/// @param binomial Link for the binomial family.
/// @return Static link-name string.
const char* link_name(GLMFamily f, GLMBinomialLink binomial) {
  switch (f) {
    case GLMFamily::Gaussian:
      return "identity";
    case GLMFamily::Binomial:
      if (binomial == GLMBinomialLink::Probit)
        return "probit";
      if (binomial == GLMBinomialLink::Cloglog)
        return "cloglog";
      return "logit";
    case GLMFamily::Poisson:
      return "log";
    case GLMFamily::Gamma:
      return "inverse";
  }
  return "unknown";
}

/// @brief Initial per-row means following R family conventions.
/// @param f Response family.
/// @param y Observed response.
/// @param prior_weight Positive prior weight.
/// @return Initialized mean.
double glm_initial_mu(GLMFamily f, double y, double prior_weight) {
  switch (f) {
    case GLMFamily::Gaussian:
      return y;
    case GLMFamily::Binomial:
      return std::clamp((prior_weight * y + 0.5) / (prior_weight + 1.0),
                        std::numeric_limits<double>::epsilon(), 1 - std::numeric_limits<double>::epsilon());
    case GLMFamily::Poisson:
      return y + 0.1;
    case GLMFamily::Gamma:
      return y;
  }
  return y;
}

/// @brief Returns d eta/d mu for IRLS while retaining the original derivative for default links.
double working_derivative(const GLMOptions& options, double eta, double mu) {
  if (options.family == GLMFamily::Binomial && options.binomial_link != GLMBinomialLink::Logit)
    return 1.0 / detail::glm_mean_derivative(options.family, eta, mu, options.binomial_link);
  return detail::glm_link_derivative(options.family, mu);
}

/// @brief Grouped likelihood inputs before computing trial proportions and precision weights.
struct GroupedBinomialRow {
  double successes; ///< Count of positive trials.
  double trials;    ///< Total number of trials in the retained row.
  double weight;    ///< Multiplicative weight on the complete grouped contribution.
};

/// @brief Difference between log factorial and the leading Stirling approximation.
long double stirling_error(long double count) {
  if (count < 16)
    return std::lgamma(count + 1) - ((count + .5L) * std::log(count) - count +
                                   .5L * std::log(2 * std::numbers::pi_v<long double>));
  const auto inv = 1 / count;
  const auto x = inv * inv;
  return inv * (1 / 12.0L + x * (-1 / 360.0L + x * (1 / 1260.0L +
                x * (-1 / 1680.0L + x * (1 / 1188.0L - x * 691 / 360360.0L)))));
}

/// @brief Evaluates a grouped count log probability using the saturated log mass and deviance.
/// @par References
/// - Loader (2002), https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf
long double grouped_binomial_log_mass(const GroupedBinomialRow& row, long double probability) {
  const long double trials = row.trials, successes = row.successes, failures = trials - successes;
  if (successes == 0)
    return trials * std::log1p(-probability);
  if (failures == 0)
    return trials * std::log(probability);
  const auto saturated = stirling_error(trials) - stirling_error(successes) - stirling_error(failures)
      - .5L * (std::log(2 * std::numbers::pi_v<long double>) + std::log(successes) + std::log(failures) - std::log(trials));
  return saturated - detail::binomial_deviance_part(successes, trials * probability)
                   - detail::binomial_deviance_part(failures, trials * (1 - probability));
}

/// @brief Determines whether dispersion is fixed at one.
/// @param f Response family.
/// @return True for binomial and Poisson.
bool glm_uses_fixed_dispersion(GLMFamily f) {
  return f == GLMFamily::Binomial || f == GLMFamily::Poisson;
}

// Matches R family AIC with integer binomial weights; fractional binomial weights
// deliberately use the weighted Bernoulli power likelihood rather than rounded trials.
/// @brief R family AIC term before the coefficient-count penalty.
/// @param f Family.
/// @param y Retained responses.
/// @param weight Positive prior weights.
/// @param mu Fitted means.
/// @param deviance Weighted deviance.
/// @return Minus twice the family log likelihood plus the dispersion penalty; NaN for fractional
/// Poisson data.
double glm_aic_contribution(
    GLMFamily                  f,
    const std::vector<double>& y,
    const std::vector<double>& weight,
    const std::vector<double>& mu,
    double                     deviance) {
  const std::size_t n = y.size();
  switch (f) {
    case GLMFamily::Gaussian: {
      double log_weights = 0.0;
      for (double w : weight)
        log_weights += std::log(w);
      return static_cast<double>(n) *
                 (std::log(deviance / static_cast<double>(n) * 2.0 * kPi) + 1.0) +
             2.0 - log_weights;
    }
    case GLMFamily::Binomial: {
      double ll = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double m = mu[i];
        ll += weight[i] * (y[i] * std::log(m) + (1.0 - y[i]) * std::log(1.0 - m));
      }
      return -2.0 * ll;
    }
    case GLMFamily::Poisson: {
      double ll = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        if (y[i] != std::floor(y[i]))
          return std::numeric_limits<double>::quiet_NaN();
        ll += weight[i] * (y[i] * std::log(mu[i]) - mu[i] - std::lgamma(y[i] + 1.0));
      }
      return -2.0 * ll;
    }
    case GLMFamily::Gamma: {
      double wsum = 0.0;
      for (const double w : weight)
        wsum += w;
      const double disp  = deviance / wsum;
      const double shape = 1.0 / disp;
      double       ll    = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double scale  = mu[i] * disp;
        const double logpdf = (shape - 1.0) * std::log(y[i]) - y[i] / scale -
                              shape * std::log(scale) - std::lgamma(shape);
        ll += weight[i] * logpdf;
      }
      return -2.0 * ll + 2.0;
    }
  }
  return 0.0;
}

} // namespace

GLM::GLM(const dstruct::DataFrame& data, const std::string& formula, GLMOptions options)
    : formula_(formula) {
  fit(data, std::move(options));
}

void GLM::fit(const dstruct::DataFrame& data, GLMOptions options) {
  options_ = options;
  if (!(options_.tol > 0.0) || !std::isfinite(options_.tol))
    throw std::invalid_argument("GLM: tol must be positive and finite");
  switch (options_.family) {
    case GLMFamily::Gaussian:
    case GLMFamily::Binomial:
    case GLMFamily::Poisson:
    case GLMFamily::Gamma:
      break;
    default:
      throw std::invalid_argument("GLM: unknown family");
  }
  if (options_.max_iter == 0)
    throw std::invalid_argument("GLM: max_iter must be at least 1");
  if (options_.binomial_link != GLMBinomialLink::Logit && options_.binomial_link != GLMBinomialLink::Probit &&
      options_.binomial_link != GLMBinomialLink::Cloglog)
    throw std::invalid_argument("GLM: unknown binomial link");
  const bool grouped = options_.trials_column.has_value();
  if (options_.family != GLMFamily::Binomial && (grouped || options_.binomial_link != GLMBinomialLink::Logit))
    throw std::invalid_argument("GLM: trial counts and alternate binomial links require the binomial family");
  if (grouped && !data.has_column(*options_.trials_column))
    throw std::invalid_argument("GLM: trials column not found: " + *options_.trials_column);
  if (options_.weights_column && !data.has_column(*options_.weights_column))
    throw std::invalid_argument("GLM: weights column not found: " + *options_.weights_column);

  std::optional<dstruct::DataFrame> nonempty_groups;
  std::vector<std::size_t> group_rows;
  if (grouped) {
    const auto& response_name = formula_.response_name();
    if (!data.has_column(response_name) ||
        data.column_type(response_name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("GLM: grouped success counts require a numeric response column");
    for (std::size_t row = 0; row < data.nrows(); ++row) {
      const auto trials = data.optional_double_at(*options_.trials_column, row);
      if (trials && *trials == 0) {
        const auto successes = data.optional_double_at(response_name, row);
        if (successes && *successes != 0)
          throw std::invalid_argument("GLM: zero trials require zero successes");
      } else {
        group_rows.push_back(row);
      }
    }
    // Empty groups have no rows in the equivalent trial data and must not define factor levels.
    if (group_rows.size() != data.nrows())
      nonempty_groups.emplace(data.take_rows(group_rows));
  }
  const auto& fit_data = nonempty_groups ? *nonempty_groups : data;
  design_ = formula_.resolve(fit_data);
  auto raw = design_.build_matrix(fit_data, /*require_response=*/true);
  const auto n = raw.X.rows(), p = raw.X.cols();
  if (p == 0 || n < p || (!grouped && n == p))
    throw std::invalid_argument("GLM: insufficient observations for the number of coefficients");
  for (double value : raw.X.data())
    if (!std::isfinite(value))
      throw std::invalid_argument("GLM: design values must be finite");
  design_matrix_ = std::move(raw.X);

  std::vector<GroupedBinomialRow> grouped_counts;
  fitted_rows_.clear();
  response_.clear();
  prior_weights_.clear();
  for (std::size_t i = 0; i < n; ++i) {
    const auto fit_row = raw.used_row_indices[i];
    const auto row = nonempty_groups ? group_rows[fit_row] : fit_row;
    const auto y = raw.y[i];
    double trials = 1;
    if (grouped) {
      const auto count = data.optional_double_at(*options_.trials_column, row);
      if (!count || !std::isfinite(*count) || *count <= 0 || *count != std::floor(*count) ||
          !std::isfinite(y) || y < 0 || y > *count || y != std::floor(y))
        throw std::invalid_argument("GLM: grouped counts must be integers with 0 <= successes <= trials");
      trials = *count;
    } else {
      detail::glm_validate_response(options_.family, y);
    }
    double weight = 1;
    if (options_.weights_column) {
      const auto w = data.optional_double_at(*options_.weights_column, row);
      if (!w || !(*w > 0.0) || !std::isfinite(*w))
        throw std::invalid_argument("GLM: fitted row weights must be finite and strictly positive");
      weight = *w;
    }
    const auto prior_weight = weight * trials;
    if (!(prior_weight > 0) || !std::isfinite(prior_weight))
      throw std::invalid_argument("GLM: effective trial weight must be finite and positive");
    if (grouped)
      grouped_counts.push_back({y, trials, weight});
    if (grouped || options_.weights_column)
      prior_weights_.push_back(prior_weight);
    response_.push_back(y / trials);
    fitted_rows_.push_back(row);
  }
  /// @brief Retrieves a retained-row prior weight without allocating unit weights.
  auto prior_weight_at = [&](std::size_t i) {
    return prior_weights_.empty() ? 1.0 : prior_weights_[i];
  };

  std::vector<double> mu(n), eta(n);
  for (std::size_t i = 0; i < n; ++i) {
    mu[i]  = glm_initial_mu(options_.family, response_[i], prior_weight_at(i));
    eta[i] = detail::glm_link(options_.family, mu[i], options_.binomial_link);
  }

  std::vector<double> beta(p, 0.0);
  std::vector<double> final_w(n, 1.0);
  double              deviance = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    deviance += prior_weight_at(i) * detail::glm_unit_deviance(options_.family, response_[i], mu[i]);
  iteration_coefficients_.clear();
  iteration_deviance_.clear();
  iteration_change_.clear();
  iteration_steps_.clear();
  converged_ = false;
  boundary_  = false;

  for (std::size_t iter = 0; iter < options_.max_iter; ++iter) {
    std::vector<double> z(n), w(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double gprime = working_derivative(options_, eta[i], mu[i]);
      z[i]                = eta[i] + (response_[i] - mu[i]) * gprime;
      const double v      = detail::glm_variance(options_.family, mu[i]);
      w[i]                = prior_weight_at(i) / (gprime * gprime * v);
    }

    linalg::DenseMatrix<double> Xw(n, p, 0.0);
    std::vector<double>         zw(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double sw = std::sqrt(w[i]);
      for (std::size_t j = 0; j < p; ++j)
        Xw(i, j) = design_matrix_(i, j) * sw;
      zw[i] = z[i] * sw;
    }

    const auto          proposed = linalg::qr(Xw).solve(zw);
    const auto          old_beta = beta;
    double              step     = 1.0;
    std::vector<double> new_eta(n), new_mu(n);
    double              new_deviance = 0.0;
    for (;;) {
      for (std::size_t j = 0; j < p; ++j)
        beta[j] = step == 1.0 ? proposed[j] : old_beta[j] + step * (proposed[j] - old_beta[j]);
      bool valid   = true;
      new_deviance = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        double v = 0.0;
        for (std::size_t j = 0; j < p; ++j)
          v += design_matrix_(i, j) * beta[j];
        new_eta[i] = v;
        new_mu[i]  = detail::glm_inverse_link(options_.family, v, options_.binomial_link);
        valid      = valid && std::isfinite(v) && std::isfinite(new_mu[i]) &&
                (options_.family == GLMFamily::Gaussian || new_mu[i] > 0.0) &&
                (options_.family != GLMFamily::Gamma || v > 0.0);
        new_deviance +=
            prior_weight_at(i) * detail::glm_unit_deviance(options_.family, response_[i], new_mu[i]);
      }
      valid = valid && std::isfinite(new_deviance);
      if (valid && (iter == 0 || new_deviance <= deviance + 1e-12 * (1.0 + std::fabs(deviance))))
        break;
      if (iter == 0 || step < 1e-12)
        throw std::runtime_error("GLM: IRLS step left the finite family domain; no valid update");
      step *= 0.5;
    }
    mu                  = std::move(new_mu);
    eta                 = std::move(new_eta);
    const double change = std::fabs(new_deviance - deviance) / (0.1 + std::fabs(new_deviance));
    iteration_coefficients_.push_back(beta);
    iteration_deviance_.push_back(new_deviance);
    iteration_change_.push_back(change);
    iteration_steps_.push_back(step);
    deviance = new_deviance;
    if (change < options_.tol) {
      converged_ = true;
      break;
    }
  }
  // Information and leverage must use the weights at the returned coefficients,
  // including when max_iter is reached, rather than the preceding working state.
  for (std::size_t i = 0; i < n; ++i) {
    const double gp = working_derivative(options_, eta[i], mu[i]);
    final_w[i]      = prior_weight_at(i) / (gp * gp * detail::glm_variance(options_.family, mu[i]));
    if (!(final_w[i] > 0.0) || !std::isfinite(final_w[i]))
      throw std::runtime_error("GLM: nonfinite or zero final working weight");
    if (options_.family == GLMFamily::Binomial && (mu[i] < 1e-8 || mu[i] > 1.0 - 1e-8))
      boundary_ = true;
  }

  coefficients_       = beta;
  fitted_             = mu;
  linear_predictor_   = eta;
  deviance_           = deviance;
  observations_       = n;
  degrees_of_freedom_ = n - p;
  final_weights_      = final_w;

  {
    double wsum = 0.0, ysum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      wsum += prior_weight_at(i);
      ysum += prior_weight_at(i) * response_[i];
    }
    const double y_bar = design_.has_intercept ? ysum / wsum
        : detail::glm_inverse_link(options_.family, 0.0, options_.binomial_link);
    null_deviance_ = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      null_deviance_ +=
          prior_weight_at(i) * detail::glm_unit_deviance(options_.family, response_[i], y_bar);
  }

  if (glm_uses_fixed_dispersion(options_.family)) {
    dispersion_ = 1.0;
  } else {
    double pearson_chisq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = detail::glm_variance(options_.family, mu[i]);
      const double d = response_[i] - mu[i];
      pearson_chisq += prior_weight_at(i) * d * d / v;
    }
    dispersion_ = pearson_chisq / static_cast<double>(degrees_of_freedom_);
  }

  linalg::DenseMatrix<double> Xw_final(n, p, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double sw = std::sqrt(final_weights_[i]);
    for (std::size_t j = 0; j < p; ++j)
      Xw_final(i, j) = design_matrix_(i, j) * sw;
  }
  const auto Ri = linalg::qr(Xw_final).r_inverse();
  xtx_inverse_  = Ri * Ri.transpose();
  covariance_   = xtx_inverse_;
  covariance_ *= dispersion_;

  standard_errors_.resize(p);
  test_statistics_.resize(p);
  p_values_.resize(p);
  for (std::size_t j = 0; j < p; ++j) {
    standard_errors_[j] = std::sqrt(std::max(0.0, covariance_(j, j)));
    test_statistics_[j] = coefficients_[j] / standard_errors_[j];
    p_values_[j]        = glm_uses_fixed_dispersion(options_.family)
                              ? 2.0 * (1.0 - random::normal_cdf(std::fabs(test_statistics_[j])))
                              : 2.0 * (1.0 - random::student_t_cdf(
                                          std::fabs(test_statistics_[j]),
                                          static_cast<double>(degrees_of_freedom_)));
  }

  leverage_.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    double q = 0.0;
    for (std::size_t a = 0; a < p; ++a) {
      double acc = 0.0;
      for (std::size_t b = 0; b < p; ++b)
        acc += xtx_inverse_(a, b) * design_matrix_(i, b);
      q += design_matrix_(i, a) * acc;
    }
    leverage_[i] = final_weights_[i] * q;
  }

  deviance_residuals_.resize(n);
  pearson_residuals_.resize(n);
  standardized_residuals_.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double d         = detail::glm_unit_deviance(options_.family, response_[i], mu[i]);
    const double sign      = (response_[i] >= mu[i]) ? 1.0 : -1.0;
    deviance_residuals_[i] = sign * std::sqrt(std::max(0.0, prior_weight_at(i) * d));

    const double v        = detail::glm_variance(options_.family, mu[i]);
    pearson_residuals_[i] = std::sqrt(prior_weight_at(i)) * (response_[i] - mu[i]) / std::sqrt(v);

    standardized_residuals_[i] =
        deviance_residuals_[i] / std::sqrt(dispersion_ * std::max(1e-12, 1.0 - leverage_[i]));
  }

  if (grouped) {
    long double log_likelihood = 0;
    for (std::size_t i = 0; i < n; ++i)
      log_likelihood += grouped_counts[i].weight * grouped_binomial_log_mass(grouped_counts[i], mu[i]);
    aic_ = static_cast<double>(2 * (p - log_likelihood));
  } else {
    std::vector<double> weight_vec(n);
    for (std::size_t i = 0; i < n; ++i)
      weight_vec[i] = prior_weight_at(i);
    aic_ = glm_aic_contribution(options_.family, response_, weight_vec, mu, deviance_) + 2.0 * static_cast<double>(p);
  }
}

std::vector<GLM::Interval> GLM::confidence_intervals(double level) const {
  if (!(level > 0.0 && level < 1.0) || !std::isfinite(level))
    throw std::invalid_argument("GLM: confidence level must be finite and in (0,1)");
  const double alpha = 1.0 - level;
  const double crit =
      glm_uses_fixed_dispersion(options_.family)
          ? random::normal_quantile(1.0 - alpha / 2.0)
          : random::student_t_quantile(1.0 - alpha / 2.0, static_cast<double>(degrees_of_freedom_));
  std::vector<Interval> out(coefficients_.size());
  for (std::size_t j = 0; j < coefficients_.size(); ++j) {
    const double margin = crit * standard_errors_[j];
    out[j]              = {coefficients_[j] - margin, coefficients_[j] + margin};
  }
  return out;
}

std::string GLM::summary() const {
  std::ostringstream out;
  out << "Call:\nglm(formula = " << formula_.text() << ", family = " << family_name(options_.family)
      << "(link = \"" << link_name(options_.family, options_.binomial_link) << "\"))\n\n";

  std::vector<double> sorted_resid = deviance_residuals_;
  std::sort(sorted_resid.begin(), sorted_resid.end());
  out << "Deviance Residuals:\n";
  out << "     Min       1Q   Median       3Q      Max\n";
  out << std::right << std::setw(9) << format_stat(sorted_resid.front(), 4) << " " << std::setw(8)
      << format_stat(quantile_type7(sorted_resid, 0.25), 4) << " " << std::setw(8)
      << format_stat(quantile_type7(sorted_resid, 0.5), 4) << " " << std::setw(8)
      << format_stat(quantile_type7(sorted_resid, 0.75), 4) << " " << std::setw(8)
      << format_stat(sorted_resid.back(), 4) << "\n\n";

  const bool fixed_dispersion = glm_uses_fixed_dispersion(options_.family);
  out << "Coefficients:\n";
  out << std::left << std::setw(16) << "" << std::right << std::setw(11) << "Estimate" << " "
      << std::setw(11) << "Std. Error" << " " << std::setw(9)
      << (fixed_dispersion ? "z value" : "t value") << " " << std::setw(11)
      << (fixed_dispersion ? "Pr(>|z|)" : "Pr(>|t|)") << "\n";
  for (std::size_t j = 0; j < coefficients_.size(); ++j) {
    out << std::left << std::setw(16) << design_.coefficient_names[j] << std::right << std::setw(11)
        << format_stat(coefficients_[j]) << " " << std::setw(11) << format_stat(standard_errors_[j])
        << " " << std::setw(9) << format_stat(test_statistics_[j], 4) << " " << std::setw(11)
        << format_pvalue(p_values_[j]) << " " << significance_stars(p_values_[j]) << "\n";
  }
  out << "---\n";
  out << "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n\n";

  if (!glm_uses_fixed_dispersion(options_.family))
    out << "(Dispersion parameter estimated: " << format_stat(dispersion_, 4) << ")\n\n";

  out << "    Null deviance: " << format_stat(null_deviance_, 4) << "  on "
      << (observations_ - (design_.has_intercept ? 1 : 0)) << "  degrees of freedom\n";
  out << "Residual deviance: " << format_stat(deviance_, 4) << "  on " << degrees_of_freedom_
      << "  degrees of freedom\n";
  out << "AIC: " << format_stat(aic_, 4) << "\n";
  out << "IRLS iterations: " << iterations() << "; converged: " << (converged_ ? "yes" : "no")
      << "\n";
  if (boundary_)
    out << "Warning: fitted probabilities near 0 or 1; check for separation.\n";

  return out.str();
}

void GLM::print_summary(std::ostream& os) const {
  os << summary();
}

void GLM::print_summary() const {
  print_summary(std::cout);
}

void GLM::validate_categorical_levels(const dstruct::DataFrame& newdata) const {
  design_.validate_categorical_levels(newdata, "GLM::predict");
}

std::vector<double> GLM::predict(const dstruct::DataFrame& newdata) const {
  return predict(newdata, GLMPredictionInterval::None).fit;
}

GLMPrediction GLM::predict(
    const dstruct::DataFrame& newdata,
    GLMPredictionInterval     interval,
    double                    level) const {
  if (!(level > 0.0 && level < 1.0) || !std::isfinite(level))
    throw std::invalid_argument("GLM: confidence level must be finite and in (0,1)");
  if (interval != GLMPredictionInterval::None && interval != GLMPredictionInterval::Confidence)
    throw std::invalid_argument("GLM: unknown prediction interval");
  validate_categorical_levels(newdata);
  const auto dm = design_.build_matrix(newdata, /*require_response=*/false);

  std::vector<double> compact_eta(dm.X.rows());
  std::vector<double> compact_fit(dm.X.rows());
  for (std::size_t i = 0; i < dm.X.rows(); ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < dm.X.cols(); ++j) {
      if (!std::isfinite(dm.X(i, j)))
        throw std::invalid_argument("GLM: query design must be finite");
      s += dm.X(i, j) * coefficients_[j];
    }
    if (!std::isfinite(s) || (options_.family == GLMFamily::Gamma && s <= 0.0))
      throw std::invalid_argument("GLM: query outside the finite link domain");
    compact_eta[i] = s;
    compact_fit[i] = detail::glm_inverse_link(options_.family, s, options_.binomial_link);
    if (!std::isfinite(compact_fit[i]))
      throw std::invalid_argument("GLM: query mean overflow");
  }

  GLMPrediction result;
  result.fit = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_fit);
  if (interval == GLMPredictionInterval::None)
    return result;

  if (!(level > 0.0 && level < 1.0) || !std::isfinite(level))
    throw std::invalid_argument("GLM: confidence level must be finite and in (0,1)");
  const double alpha = 1.0 - level;
  const double crit =
      glm_uses_fixed_dispersion(options_.family)
          ? random::normal_quantile(1.0 - alpha / 2.0)
          : random::student_t_quantile(1.0 - alpha / 2.0, static_cast<double>(degrees_of_freedom_));

  std::vector<double> compact_se(dm.X.rows());
  std::vector<double> compact_lo(dm.X.rows());
  std::vector<double> compact_hi(dm.X.rows());
  for (std::size_t i = 0; i < dm.X.rows(); ++i) {
    double q = 0.0;
    for (std::size_t a = 0; a < dm.X.cols(); ++a) {
      double acc = 0.0;
      for (std::size_t b = 0; b < dm.X.cols(); ++b)
        acc += xtx_inverse_(a, b) * dm.X(i, b);
      q += dm.X(i, a) * acc;
    }
    const double se_eta = std::sqrt(std::max(0.0, dispersion_ * q));
    const double lo_eta = compact_eta[i] - crit * se_eta;
    const double hi_eta = compact_eta[i] + crit * se_eta;

    // Response-scale SE via the delta method; the interval itself is
    // computed by back-transforming the link-scale bounds so it always
    // respects the family's natural range (e.g. binomial stays in [0, 1]).
    const double dmu_deta = detail::glm_mean_derivative(
        options_.family, compact_eta[i], compact_fit[i], options_.binomial_link);
    compact_se[i] = std::fabs(dmu_deta) * se_eta;
    compact_lo[i] = detail::glm_inverse_link(options_.family, lo_eta, options_.binomial_link);
    compact_hi[i] = detail::glm_inverse_link(options_.family, hi_eta, options_.binomial_link);
    if (options_.family == GLMFamily::Gamma) {
      compact_lo[i] = 1.0 / hi_eta;
      compact_hi[i] = lo_eta > 0.0 ? 1.0 / lo_eta : std::numeric_limits<double>::infinity();
    }
    if (compact_lo[i] > compact_hi[i])
      std::swap(compact_lo[i], compact_hi[i]);
  }

  result.se_fit = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_se);
  result.lower  = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_lo);
  result.upper  = expand_to_full(dm.used_row_indices, newdata.nrows(), compact_hi);
  return result;
}

dstruct::DataFrame GLM::predict_frame(
    const dstruct::DataFrame& newdata,
    GLMPredictionInterval     interval,
    double                    level) const {
  const auto         pred = predict(newdata, interval, level);
  dstruct::DataFrame frame;
  frame.add_column("fit", pred.fit);
  if (interval != GLMPredictionInterval::None) {
    frame.add_column("se_fit", pred.se_fit);
    frame.add_column("lwr", pred.lower);
    frame.add_column("upr", pred.upper);
  }
  return frame;
}

dstruct::DataFrame GLM::iteration_history() const {
  dstruct::DataFrame  out;
  std::vector<double> index(iterations());
  for (std::size_t i = 0; i < iterations(); ++i)
    index[i] = static_cast<double>(i + 1);
  out.add_column("iteration", index);
  out.add_column("deviance", iteration_deviance_);
  out.add_column("relative_change", iteration_change_);
  out.add_column("step_fraction", iteration_steps_);
  for (std::size_t j = 0; j < rank(); ++j) {
    std::vector<double> column(iterations());
    for (std::size_t i = 0; i < iterations(); ++i)
      column[i] = iteration_coefficients_[i][j];
    out.add_column("beta:" + coefficient_names()[j], column);
  }
  return out;
}

dstruct::DataFrame GLM::working_data(std::size_t iteration) const {
  if (iteration >= iterations())
    throw std::out_of_range("GLM::working_data: invalid iteration");
  std::vector<double> row(observations_), mu(observations_), eta(observations_), w(observations_),
      z(observations_);
  for (std::size_t i = 0; i < observations_; ++i) {
    row[i]             = static_cast<double>(fitted_rows_[i]);
    const double prior = prior_weights_.empty() ? 1.0 : prior_weights_[i];
    if (iteration == 0) {
      mu[i]  = glm_initial_mu(options_.family, response_[i], prior);
      eta[i] = detail::glm_link(options_.family, mu[i], options_.binomial_link);
    } else {
      eta[i] = 0.0;
      for (std::size_t j = 0; j < rank(); ++j)
        eta[i] += design_matrix_(i, j) * iteration_coefficients_[iteration - 1][j];
      mu[i] = detail::glm_inverse_link(options_.family, eta[i], options_.binomial_link);
    }
    const double gp = working_derivative(options_, eta[i], mu[i]);
    w[i]            = prior / (gp * gp * detail::glm_variance(options_.family, mu[i]));
    z[i]            = eta[i] + (response_[i] - mu[i]) * gp;
  }
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("response", response_);
  out.add_column("mu", mu);
  out.add_column("eta", eta);
  out.add_column("weight", w);
  out.add_column("z", z);
  return out;
}

dstruct::DataFrame GLM::coefficient_table(double level) const {
  const auto          ci = confidence_intervals(level);
  std::vector<double> lo(rank()), hi(rank());
  for (std::size_t j = 0; j < rank(); ++j) {
    lo[j] = ci[j].lower;
    hi[j] = ci[j].upper;
  }
  dstruct::DataFrame out;
  out.add_column("term", coefficient_names());
  out.add_column("estimate", coefficients_);
  out.add_column("std_error", standard_errors_);
  out.add_column("statistic", test_statistics_);
  out.add_column("p_value", p_values_);
  out.add_column("lower", lo);
  out.add_column("upper", hi);
  return out;
}

dstruct::DataFrame GLM::training_details() const {
  std::vector<double> row(observations_), prior(observations_, 1.0);
  for (std::size_t i = 0; i < observations_; ++i)
    row[i] = static_cast<double>(fitted_rows_[i]);
  if (!prior_weights_.empty())
    prior = prior_weights_;
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("response", response_);
  out.add_column("fitted", fitted_);
  out.add_column("eta", linear_predictor_);
  out.add_column("prior_weight", prior);
  out.add_column("working_weight", final_weights_);
  out.add_column("deviance_residual", deviance_residuals_);
  out.add_column("pearson_residual", pearson_residuals_);
  out.add_column("standardized_residual", standardized_residuals_);
  out.add_column("leverage", leverage_);
  return out;
}

dstruct::DataFrame GLM::model_summary() const {
  dstruct::DataFrame out;
  out.add_column("family", std::vector<std::string>{family_name(family())});
  out.add_column("link", std::vector<std::string>{link_name(family(), options_.binomial_link)});
  out.add_column("n", std::vector<double>{static_cast<double>(observations_)});
  out.add_column("p", std::vector<double>{static_cast<double>(rank())});
  out.add_column("df", std::vector<double>{static_cast<double>(degrees_of_freedom_)});
  out.add_column("deviance", std::vector<double>{deviance_});
  out.add_column("null_deviance", std::vector<double>{null_deviance_});
  out.add_column("dispersion", std::vector<double>{dispersion_});
  out.add_column("aic", std::vector<double>{aic_});
  out.add_column("iterations", std::vector<double>{static_cast<double>(iterations())});
  out.add_column("converged", std::vector<std::string>{converged_ ? "yes" : "no"});
  out.add_column("boundary", std::vector<std::string>{boundary_ ? "yes" : "no"});
  return out;
}

dstruct::DataFrame GLM::binomial_score(const dstruct::DataFrame& data, double threshold) const {
  if (family() != GLMFamily::Binomial)
    throw std::invalid_argument("GLM::binomial_score: binomial family required");
  if (!(threshold > 0 && threshold < 1) || !std::isfinite(threshold))
    throw std::invalid_argument("GLM::binomial_score: threshold must be in (0,1)");
  validate_categorical_levels(data);
  const auto raw     = design_.build_matrix(data, true);
  const auto pred    = predict(data);
  double     correct = 0.0, brier = 0.0, loss = 0.0;
  for (std::size_t i = 0; i < raw.y.size(); ++i) {
    detail::glm_validate_response(GLMFamily::Binomial, raw.y[i]);
    const double y = raw.y[i], p = pred[raw.used_row_indices[i]];
    correct += static_cast<double>((p >= threshold) == (y == 1.0));
    brier += (p - y) * (p - y);
    loss -= y * std::log(p) + (1 - y) * std::log1p(-p);
  }
  const double       n = static_cast<double>(raw.y.size());
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{n});
  out.add_column("accuracy", std::vector<double>{correct / n});
  out.add_column("brier", std::vector<double>{brier / n});
  out.add_column("log_loss", std::vector<double>{loss / n});
  return out;
}

graphics::RPlot GLM::plot_residuals_vs_fitted() const {
  auto p = graphics::RPlot::create();
  p.points(fitted_, deviance_residuals_, "deviance residuals");
  p.title("Residuals vs Fitted").x_label("Fitted values").y_label("Residuals");
  return p;
}

graphics::RPlot GLM::plot_normal_qq() const {
  std::vector<double> sorted = standardized_residuals_;
  std::sort(sorted.begin(), sorted.end());
  const std::size_t   n = sorted.size();
  std::vector<double> theoretical(n);
  for (std::size_t i = 0; i < n; ++i)
    theoretical[i] =
        random::normal_quantile((static_cast<double>(i) + 0.5) / static_cast<double>(n));

  auto p = graphics::RPlot::create();
  p.points(theoretical, sorted, "standardized deviance residuals");
  p.title("Normal Q-Q").x_label("Theoretical Quantiles").y_label("Standardized residuals");
  return p;
}

graphics::RPlot GLM::plot_scale_location() const {
  std::vector<double> sqrt_abs_std(standardized_residuals_.size());
  for (std::size_t i = 0; i < standardized_residuals_.size(); ++i)
    sqrt_abs_std[i] = std::sqrt(std::fabs(standardized_residuals_[i]));

  auto p = graphics::RPlot::create();
  p.points(fitted_, sqrt_abs_std, "sqrt(|standardized residuals|)");
  p.title("Scale-Location").x_label("Fitted values").y_label("sqrt(|Standardized residuals|)");
  return p;
}

graphics::RPlot GLM::plot_residuals_vs_leverage() const {
  auto p = graphics::RPlot::create();
  p.points(leverage_, standardized_residuals_, "standardized residuals");
  p.title("Residuals vs Leverage").x_label("Leverage").y_label("Standardized residuals");
  return p;
}

void GLM::save_diagnostic_plots(const std::string& path_prefix) const {
  plot_residuals_vs_fitted().save(path_prefix + "_residuals_vs_fitted.svg");
  plot_normal_qq().save(path_prefix + "_normal_qq.svg");
  plot_scale_location().save(path_prefix + "_scale_location.svg");
  plot_residuals_vs_leverage().save(path_prefix + "_residuals_vs_leverage.svg");
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout GLM::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_normal_qq(), plot_scale_location(), plot_residuals_vs_leverage()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
