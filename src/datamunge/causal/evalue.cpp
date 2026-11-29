/// @file evalue.cpp
/// @brief E-values and bias factors.

#include <datamunge/causal/evalue.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace datamunge::causal {

/// @brief Helpers private to this file.
namespace {

/// @brief E-value of a risk ratio (inverted first when below 1).
double e_of(double rr) {
  if (rr < 1) rr = 1 / rr;
  return rr + std::sqrt(rr * (rr - 1));
}

} // namespace

double bias_factor(double exposure_confounder, double confounder_outcome) {
  if (!(exposure_confounder >= 1) || !(confounder_outcome >= 1) || !std::isfinite(exposure_confounder) ||
      !std::isfinite(confounder_outcome))
    throw std::invalid_argument("bias_factor: risk ratios must be finite and at least 1");
  return exposure_confounder * confounder_outcome / (exposure_confounder + confounder_outcome - 1);
}

EValue e_value(double risk_ratio, double lower, double upper) {
  if (!(risk_ratio > 0) || !std::isfinite(risk_ratio)) throw std::invalid_argument("e_value: risk ratio must be positive and finite");
  if ((!std::isnan(lower) && !(lower > 0 && lower <= risk_ratio)) || (!std::isnan(upper) && !(upper >= risk_ratio)))
    throw std::invalid_argument("e_value: limits must be positive and bracket the estimate");
  EValue out;
  out.point = e_of(risk_ratio);
  if (std::isnan(lower) && std::isnan(upper)) {
    out.limit = std::numeric_limits<double>::quiet_NaN();
  } else if ((!std::isnan(lower) && lower <= 1 && (std::isnan(upper) || upper >= 1) && risk_ratio >= 1) ||
             (risk_ratio < 1 && !std::isnan(upper) && upper >= 1)) {
    out.limit = 1;
  } else if (risk_ratio >= 1) {
    out.limit = std::isnan(lower) ? std::numeric_limits<double>::quiet_NaN() : e_of(lower);
  } else {
    out.limit = std::isnan(upper) ? std::numeric_limits<double>::quiet_NaN() : e_of(upper);
  }
  return out;
}

} // namespace datamunge::causal
