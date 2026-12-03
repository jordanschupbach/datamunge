/// @file power_transform.cpp
/// @brief C++ wrappers over the C power transforms (power_transform.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/power_transform.h>
#include <datamunge/stats/power_transform.hpp>

namespace datamunge::stats {

namespace {

/// @brief The C record of @p t.
datamunge_stats_FittedPowerTransform to_c(const FittedPowerTransform& t) {
  return {static_cast<datamunge_stats_PowerTransformFamily>(t.family), t.lambda, t.profile_log_likelihood,
          t.at_search_limit ? 1 : 0};
}

/// @brief The C++ record of @p t.
FittedPowerTransform from_c(const datamunge_stats_FittedPowerTransform& t) {
  return {static_cast<PowerTransformFamily>(t.family), t.lambda, t.profile_log_likelihood, t.at_search_limit != 0};
}

} // namespace

double FittedPowerTransform::apply(double value) const {
  const auto c = to_c(*this);
  double out = 0;
  base::check(datamunge_stats_FittedPowerTransform_apply(&c, value, &out));
  return out;
}

double FittedPowerTransform::inverse(double value) const {
  const auto c = to_c(*this);
  double out = 0;
  base::check(datamunge_stats_FittedPowerTransform_inverse(&c, value, &out));
  return out;
}

FittedPowerTransform fit_box_cox(const std::vector<double>& sample, double lower, double upper) {
  datamunge_stats_FittedPowerTransform out{};
  base::check(datamunge_stats_fit_box_cox(sample.data(), sample.size(), lower, upper, &out));
  return from_c(out);
}

FittedPowerTransform fit_yeo_johnson(const std::vector<double>& sample, double lower, double upper) {
  datamunge_stats_FittedPowerTransform out{};
  base::check(datamunge_stats_fit_yeo_johnson(sample.data(), sample.size(), lower, upper, &out));
  return from_c(out);
}

} // namespace datamunge::stats
